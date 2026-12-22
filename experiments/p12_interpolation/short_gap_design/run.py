"""Train the four prespecified P12 short-gap interpolators on identical HR/Temp queries."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from .. import _grafiti, data as archive_data, methods as original_methods, run as common
from . import data, methods

METRICS = ("hr_mae_bpm", "temp_mae_c", "pooled_standardized_mse",
           "hr_change_mae_bpm", "temp_change_mae_c")
CHANGE_DIAGNOSTICS = ("predicted_hr_abs_change_bpm", "predicted_temp_abs_change_c",
                      "observed_hr_abs_change_bpm", "observed_temp_abs_change_c")
RESOURCES = ("peak_training_mib", "peak_inference_mib", "inference_ms_per_stay",
             "training_ms_per_step")
COLS = [archive_data.FEATURE_NAMES.index(name) for name in ("HR", "Temp")]
DEFAULT_OUTPUT = archive_data.ROOT / "storage/p12_short_gap/full"


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def losses(cpu, predictions, scales):
    """Return one reduced observation per stay/metric. Native scales use training stays."""
    target = cpu["target"].numpy()
    if tuple(predictions.shape) != target.shape:
        raise ValueError(f"Unexpected prediction shape {tuple(predictions.shape)} for {target.shape}")
    rows = np.arange(len(target))[:, None, None]
    start = cpu["gap_start"].numpy()
    if not (cpu["gap_end"].numpy() == start + 2).all():
        raise ValueError("The short-gap protocol requires exactly two adjacent query hours.")
    hours = start[:, None, None] + np.arange(2)[None, :, None]
    coords = rows, hours, COLS
    mask = cpu["score_mask"].numpy()
    if not (mask[coords].all() and mask.sum() == 4 * len(target)):
        raise ValueError("Every stay must score precisely two HR and two Temp observations.")
    predicted = predictions.detach().cpu().numpy()
    prediction = predicted[coords].astype(np.float64)
    truth = target[coords].astype(np.float64)
    err = prediction - truth
    if not np.isfinite(err).all():
        raise FloatingPointError("Nonfinite target or prediction in a scored coordinate.")
    absolute = np.abs(err).mean(axis=1) * scales
    change = np.abs(err[:, 1] - err[:, 0]) * scales
    reduced = np.column_stack((absolute, np.square(err).mean(axis=(1, 2)), change))
    change_magnitudes = np.column_stack((np.abs(prediction[:, 1] - prediction[:, 0]) * scales,
                                         np.abs(truth[:, 1] - truth[:, 0]) * scales))
    return reduced, change_magnitudes


@torch.inference_mode()
def evaluate(model, dataset, args, device, scales, eval_seed, *, profile=False):
    model.eval()
    batches = common.loader(dataset, args.batch_size)
    if not len(batches):
        raise ValueError("Empty evaluation split.")
    if profile:
        warm = common.to_device(next(iter(batches)), device)
        methods.predict(model, warm)
        common.sync(device)
        del warm
        common.reset_peak(device)
    common.seed_all(eval_seed)
    elapsed = 0.
    scores, magnitudes, keys = [], [], []
    for cpu in batches:
        batch = common.to_device(cpu, device)
        if profile:
            common.sync(device)
            start = time.perf_counter()
        predictions = methods.predict(model, batch)
        if profile:
            common.sync(device)
            elapsed += time.perf_counter() - start
        reduced, changes = losses(cpu, predictions, scales)
        scores.append(reduced)
        magnitudes.append(changes)
        keys.append(np.column_stack((cpu["stay_id"].numpy(), cpu["gap_start"].numpy())))
        del predictions, batch
    scores, keys = np.concatenate(scores), np.concatenate(keys)
    if len(np.unique(keys[:, 0])) != len(dataset):
        raise ValueError("Evaluation requires one window per distinct eligible stay.")
    coverage = dict(eligible_stays=len(dataset), scored_values_per_target=2 * len(dataset),
                    support_sha256=hashlib.sha256(keys.astype("<i8").tobytes()).hexdigest())
    metrics = dict(zip(METRICS, scores.mean(axis=0).tolist(), strict=True))
    resources = dict(peak_inference_mib=common.peak(device) if profile else None,
                     inference_ms_per_stay=1000 * elapsed / len(dataset) if profile else None)
    diagnostics = dict(zip(CHANGE_DIAGNOSTICS, np.concatenate(magnitudes).mean(axis=0).tolist(), strict=True))
    return dict(metrics=metrics, change_diagnostics=diagnostics, coverage=coverage, **resources), scores


def capture_rng(device):
    np_state = list(np.random.get_state())
    np_state[1] = np_state[1].tolist()
    state = dict(python=random.getstate(), numpy=np_state, torch=torch.get_rng_state())
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    name, keys, index, gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), index, gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def fit(model, splits, args, device, scales, seed, folder, protocol_id):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    resume = folder / "training.pt"
    best, best_epoch, best_weights = math.inf, 0, None
    train_peak, elapsed, steps = None, 0., 0
    history = []
    best_validation = None
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol_sha256"] != protocol_id or state["seed"] != seed or state["name"] != folder.parent.name:
            raise ValueError(f"Checkpoint protocol, seed or model mismatch at {resume}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["validation_history"]
        best_validation = state["best_validation"]
        best, best_epoch, best_weights = state["best"], state["best_epoch"], state["best_weights"]
        train_peak, elapsed, steps = state["peak_training_mib"], state["train_seconds"], state["train_steps"]
        restore_rng(state["rng"], device)
        del state
    train = splits["train"]
    schedule = train.dataset if isinstance(train, Subset) else train
    for epoch in range(len(history) + 1, args.max_epochs + 1):
        if len(history) - best_epoch >= args.patience:
            break
        schedule.set_epoch(epoch)
        epoch_seed = seed * 1000003 + epoch
        batches = common.loader(train, args.batch_size, shuffle=True, seed=epoch_seed)
        model.train()
        common.sync(device)
        common.reset_peak(device)
        started = time.perf_counter()
        for cpu in batches:
            optimizer.zero_grad(set_to_none=True)
            batch = common.to_device(cpu, device)
            loss = methods.training_loss(model, batch, epoch=epoch)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite loss in {folder}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            methods.post_step(model)
            del loss, batch
        common.sync(device)
        elapsed += time.perf_counter() - started
        steps += len(batches)
        measured = common.peak(device)
        if measured is not None:
            train_peak = max(measured, train_peak or 0.)
        optimizer.zero_grad(set_to_none=True)
        # Compare stochastic estimators under the same validation draws every epoch,
        # without allowing those draws to perturb the next epoch's training stream.
        train_rng = capture_rng(device)
        val, _ = evaluate(model, splits["validation"], args, device, scales, seed)
        restore_rng(train_rng, device)
        value = val["metrics"]["pooled_standardized_mse"]
        history.append(value)
        if value < best:
            best, best_epoch, best_validation = value, epoch, val
            best_weights = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
        common.save_weights(resume, dict(protocol_sha256=protocol_id, seed=seed, name=folder.parent.name,
                                         model=model.state_dict(), optimizer=optimizer.state_dict(),
                                         rng=train_rng, validation_history=history, best=best,
                                         best_epoch=best_epoch, best_weights=best_weights, best_validation=best_validation,
                                         peak_training_mib=train_peak, train_seconds=elapsed, train_steps=steps))
        print(f"{folder.parent.name} seed {seed} epoch {epoch} validation MSE {value:.7g}; "
              f"best epoch {best_epoch}", flush=True)
    if best_weights is None:
        raise RuntimeError(f"No valid checkpoint in {folder}")
    common.save_weights(folder / "best.pt", best_weights)
    model.load_state_dict(best_weights)
    return dict(best_epoch=best_epoch, epochs=len(history), validation_mse=best,
                validation_history=history, validation_metrics=best_validation["metrics"],
                validation_change=best_validation["change_diagnostics"], peak_training_mib=train_peak,
                training_ms_per_step=1000 * elapsed / steps)


def one_run(name, seed, cohort, splits, args, device, scales, protocol_id):
    key = "reference" if name == "linear" else str(seed)
    folder = args.output / "fits" / name / key
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "fit.json"
    reduced = folder / "per_stay_errors.npz"
    if result.is_file():
        cached = common.read_json(result)
        if (cached["protocol_sha256"] != protocol_id
            or common.digest(reduced) != cached["errors_sha256"]
            or (name != "linear" and common.digest(folder / "best.pt") != cached["checkpoint_sha256"])):
            raise ValueError(f"Incompatible or damaged fit at {folder}")
        return
    common.seed_all(seed)
    model = methods.build_model(name, cohort.n_features, hidden_size=args.hidden_size).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    details = dict(peak_training_mib=None, training_ms_per_step=None)
    if name != "linear":
        details = fit(model, splits, args, device, scales, seed, folder, protocol_id)
        details["checkpoint_sha256"] = common.digest(folder / "best.pt")
    else:
        validation, _ = evaluate(model, splits["validation"], args, device, scales, seed)
        details["validation_metrics"] = validation["metrics"]
        details["validation_change"] = validation["change_diagnostics"]
        details["validation_mse"] = validation["metrics"]["pooled_standardized_mse"]
    outcome, scores = evaluate(model, splits["test"], args, device, scales, seed, profile=True)
    tmp = reduced.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **dict(zip(METRICS, scores.T, strict=True)))
    os.replace(tmp, reduced)
    common.write_json(result, dict(protocol_sha256=protocol_id, name=name,
                                   seed=None if name == "linear" else seed,
                                   trainable_parameters=parameters, errors_sha256=common.digest(reduced),
                                   **details, **outcome))
    (folder / "training.pt").unlink(missing_ok=True)
    print(f"{name} {key} complete; test MSE {outcome['metrics']['pooled_standardized_mse']:.7g}", flush=True)


def aggregate(root, manifest, protocol_id):
    included = []
    pending = {}
    coverage = None
    for name in methods.MODELS:
        expected = [None] if name == "linear" else manifest["fit_seeds"]
        fits = []
        for seed in expected:
            key = "reference" if seed is None else str(seed)
            path = root / "fits" / name / key / "fit.json"
            if not path.is_file():
                pending.setdefault(name, []).append(key)
                continue
            fit_result = common.read_json(path)
            if (fit_result["protocol_sha256"] != protocol_id or fit_result["name"] != name
                or fit_result["seed"] != seed):
                raise ValueError(f"Unexpected fit at {path}")
            if coverage is None:
                coverage = fit_result["coverage"]
            if fit_result["coverage"] != coverage:
                raise ValueError("Test support or order differs across fits.")
            fits.append(fit_result)
        if not fits:
            continue
        if any(f["trainable_parameters"] != fits[0]["trainable_parameters"] for f in fits):
            raise ValueError(f"Parameter count changed between {name} fits.")
        included.append(dict(name=name, seeds=[f["seed"] for f in fits if f["seed"] is not None],
                             complete=len(fits) == len(expected), trainable_parameters=fits[0]["trainable_parameters"],
                             metrics={m: common.estimate(f["metrics"][m] for f in fits) for m in METRICS},
                             resources={r: common.estimate(f[r] for f in fits) for r in RESOURCES}))
    common.write_json(root / "summary.json", dict(protocol=manifest["protocol"], protocol_sha256=protocol_id,
                                                  coverage=coverage, methods=included, pending=pending))


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=archive_data.DEFAULT_DATA)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--methods", nargs="+", choices=methods.MODELS, default=list(methods.MODELS))
    cli.add_argument("--seeds", nargs="+", type=int, default=list(common.SEEDS))
    cli.add_argument("--mask-seed", type=int, default=common.DEFAULTS["mask_seed"])
    cli.add_argument("--batch-size", type=int, default=common.DEFAULTS["batch_size"])
    cli.add_argument("--max-epochs", type=int, default=common.DEFAULTS["max_epochs"])
    cli.add_argument("--patience", type=int, default=common.DEFAULTS["patience"])
    cli.add_argument("--learning-rate", type=float, default=common.DEFAULTS["learning_rate"])
    cli.add_argument("--hidden-size", type=int, help="Override all learned widths for a pilot.")
    cli.add_argument("--max-windows", type=int, help="Cap stays per split for a pilot.")
    args = cli.parse_args(argv)
    if (min(args.batch_size, args.max_epochs, args.patience) < 1 or args.mask_seed < 0
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or
        any(x is not None and x < 1 for x in (args.max_windows, args.hidden_size))):
        cli.error("Invalid training or mask settings.")
    if not set(args.seeds).issubset(common.SEEDS) or len(set(args.seeds)) != len(args.seeds):
        cli.error(f"Specify distinct fit seeds from {common.SEEDS}.")
    if len(set(args.methods)) != len(args.methods):
        cli.error("Specify distinct methods.")
    return args


def run(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
    elif device.type != "cpu":
        raise ValueError("Use CUDA or CPU.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    settings = {key: getattr(args, key) for key in common.DEFAULTS}
    full = settings == common.DEFAULTS and device.type == "cuda"
    if not full and args.output.resolve() == DEFAULT_OUTPUT.resolve():
        raise ValueError("Pilot settings require a separate --output.")
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cohort = data.load_cohort(args.data, mask_seed=args.mask_seed)
        splits = dict(cohort.splits)
        if args.max_windows is not None:
            for i, (name, split) in enumerate(splits.items()):
                if len(split) > args.max_windows:
                    indices = np.random.default_rng(args.mask_seed + i).choice(
                        len(split), args.max_windows, replace=False)
                    splits[name] = Subset(split, sorted(indices.tolist()))
        if not all(len(split) for split in splits.values()):
            raise ValueError("Every split needs at least one eligible stay.")
        scales = np.array([cohort.provenance["scaling"][name]["scale"] for name in ("HR", "Temp")])
        if not np.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("Invalid training standard deviations for native-unit scoring.")
        code = [Path(m.__file__).resolve() for m in (data, methods, common, archive_data, original_methods, _grafiti)]
        code.extend(archive_data.ROOT / rel for rel in ("models/DTAMI_C.py", "models/DTAMI_C_Interpolation.py",
                    "models/mTAN.py", "layers/mTAN/models.py", "utils/ExpConfigs.py", "utils/globals.py"))
        code.extend([Path(__file__).resolve(), Path(__file__).with_name("feasibility.py")])
        hardware = dict(host=platform.node(), device=str(device), cpu_threads=torch.get_num_threads(),
                        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if device.type == "cuda":
            gpu = torch.cuda.get_device_properties(device)
            hardware.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory, gpu_uuid=str(gpu.uuid))
        manifest = dict(schema_version=1, protocol="publication" if full else "pilot", settings=settings,
                        fit_seeds=list(common.SEEDS), methods=list(methods.MODELS), default_widths=methods.DEFAULT_WIDTHS,
                        source=cohort.provenance, hardware=hardware,
                        split_stays={name: len(split) for name, split in splits.items()},
                        validation="Minimum pooled standardized MSE over four targets per stay; patience counts epochs.",
                        change_error="Absolute error in the hour-2 minus hour-1 change, by signal in native units.",
                        timing="Inference: synchronized predict only, after one discarded warm-up batch. "
                               "Training: synchronized training epoch wall time per optimizer step, including data transfer.",
                        memory="Maximum PyTorch allocated tensor memory (MiB); training and inference measured separately.",
                        code_sha256={str(p.relative_to(archive_data.ROOT)): common.digest(p) for p in code},
                        grafiti_upstream=dict(commit=_grafiti.UPSTREAM_REVISION, sha256=_grafiti.SOURCES))
        protocol_id = fingerprint(manifest)
        protocol_path = root / "protocol.json"
        if protocol_path.exists() and fingerprint(common.read_json(protocol_path)) != protocol_id:
            raise ValueError(f"Run settings, source, code or hardware changed; choose another output: {root}")
        common.write_json(protocol_path, manifest)
        aggregate(root, manifest, protocol_id)
        for name in args.methods:
            for seed in ([0] if name == "linear" else args.seeds):
                one_run(name, seed, cohort, splits, args, device, scales, protocol_id)
                aggregate(root, manifest, protocol_id)


if __name__ == "__main__":
    run(arguments())

