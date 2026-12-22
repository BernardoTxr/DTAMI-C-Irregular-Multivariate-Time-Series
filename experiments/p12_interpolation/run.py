"""Train and evaluate the P12 two-sided interpolation benchmark on shared masks."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from . import _grafiti, data, methods

GAPS = data.GAP_HOURS
SEEDS = (2024, 2025, 2026, 2027, 2028)
DEFAULTS = dict(mask_seed=2026, batch_size=16, max_epochs=300, patience=10,
                learning_rate=0.001, hidden_size=None, max_windows=None)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def save_weights(path, payload):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def loader(dataset, batch_size, shuffle=False, seed=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),
                      collate_fn=data.collate_fn)


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return None


def estimate(values):
    values = [value for value in values if value is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None}


@torch.inference_mode()
def evaluate(model, dataset, args, device, seed, *, profile=False):
    """Pool errors over scored coordinates; keep coverage separate for each width."""
    model.eval()
    batches = loader(dataset, args.batch_size)
    if not len(batches):
        raise ValueError("An evaluation split has no eligible windows.")
    if profile:
        warm = to_device(next(iter(batches)), device)
        methods.predict(model, warm)
        sync(device)
        del warm
        reset_peak(device)
    seed_all(seed)
    totals = {gap: [0., 0., 0, set()] for gap in GAPS}
    elapsed = 0.
    windows = 0
    peak_mib = None
    for cpu in batches:
        batch = to_device(cpu, device)
        if profile:
            sync(device)
            start = time.perf_counter()
        predictions = methods.predict(model, batch)
        if profile:
            sync(device)
            elapsed += time.perf_counter() - start
            peak_mib = peak(device)
        if predictions.shape != cpu["target"].shape:
            raise ValueError(f"Unexpected prediction shape {tuple(predictions.shape)}")
        predicted = predictions.detach().cpu().numpy()
        mask = cpu["score_mask"].numpy()
        target = cpu["target"].numpy()
        widths = cpu["gap_hours"].numpy()
        ids = cpu["stay_id"].numpy()
        windows += len(ids)
        if not np.isin(widths, GAPS).all() or not mask.any(axis=(1, 2)).all():
            raise ValueError("Each evaluation window must have a supported width and target.")
        for gap in np.unique(widths):
            rows = widths == gap
            keep = mask[rows]
            error = predicted[rows][keep].astype(np.float64) - target[rows][keep]
            if not np.isfinite(error).all():
                raise FloatingPointError(f"Nonfinite prediction or target in {gap} h window.")
            acc = totals[gap]
            acc[0] += float(np.dot(error, error))
            acc[1] += float(np.abs(error).sum())
            acc[2] += len(error)
            acc[3].update(ids[rows].tolist())
        del predictions, batch
    squared = sum(row[0] for row in totals.values())
    count = sum(row[2] for row in totals.values())
    by_gap = {}
    for gap, (square, absolute, n, stays) in totals.items():
        by_gap[str(gap)] = dict(mse=square/n if n else None, mae=absolute/n if n else None,
                                observed_targets=n, eligible_stays=len(stays))
    return dict(by_gap=by_gap, pooled_mse=squared/count, windows=windows,
                peak_inference_mib=peak_mib,
                inference_ms_per_window=elapsed*1000/windows if profile else None)


def fit(model, splits, args, device, seed, folder):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    resume = folder / "training.pt"
    history = []
    best, best_epoch, best_weights = math.inf, 0, None
    train_peak = None
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best, best_epoch, best_weights = state["best"], state["best_epoch"], state["best_weights"]
        train_peak = state["peak_training_mib"]
        del state
    for epoch in range(len(history) + 1, args.max_epochs + 1):
        if len(history) - best_epoch >= args.patience:
            break
        epoch_seed = seed * 1000003 + epoch
        seed_all(epoch_seed)
        model.train()
        reset_peak(device)
        batches = loader(splits["train"], args.batch_size, shuffle=True, seed=epoch_seed)
        for step, cpu in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = to_device(cpu, device)
            loss = methods.training_loss(model, batch)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss in epoch {epoch}.")
            loss.backward()
            optimizer.step()
            methods.post_step(model)
            del loss, batch
            if len(batches) > 100 and (step == 1 or step % 250 == 0):
                print(f"{model.__class__.__module__} seed {seed} epoch {epoch} "
                      f"training batch {step}/{len(batches)}", flush=True)
        measured = peak(device)
        if measured is not None:
            train_peak = max(measured, train_peak or 0.)
        optimizer.zero_grad(set_to_none=True)
        val = evaluate(model, splits["validation"], args, device, seed)
        value = val["pooled_mse"]
        history.append(value)
        if value < best:
            best, best_epoch = value, epoch
            best_weights = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
        save_weights(resume, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  history=history, best=best, best_epoch=best_epoch,
                                  best_weights=best_weights, peak_training_mib=train_peak))
        print(f"{folder.name} epoch {epoch} validation MSE {value:.6g} best epoch {best_epoch}", flush=True)
    if best_weights is None:
        raise RuntimeError("Training produced no eligible checkpoint.")
    save_weights(folder / "best.pt", best_weights)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return dict(best_epoch=best_epoch, epochs=len(history), validation_mse=best,
                validation_history=history, peak_training_mib=train_peak)


def one_run(name, seed, cohort, splits, args, device, root):
    key = "reference" if name == "linear" else str(seed)
    folder = root / "fits" / name / key
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "fit.json"
    if result.exists():
        cached = read_json(result)
        if name != "linear" and digest(folder / "best.pt") != cached["checkpoint_sha256"]:
            raise ValueError(f"Saved checkpoint changed for {folder}")
        return
    seed_all(seed)
    model = methods.build_model(name, cohort.n_features, hidden_size=args.hidden_size).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    details = dict(peak_training_mib=None)
    if name != "linear":
        details = fit(model, splits, args, device, seed, folder)
        details["checkpoint_sha256"] = digest(folder / "best.pt")
    outcome = evaluate(model, splits["test"], args, device, seed, profile=True)
    write_json(result, dict(name=name, seed=None if name == "linear" else seed,
                            trainable_parameters=parameter_count, **details, **outcome))
    (folder / "training.pt").unlink(missing_ok=True)
    print(f"{name} {key} tested on {outcome['windows']} windows", flush=True)


def aggregate(root, manifest):
    publication = manifest["protocol"] == "publication"
    included, pending = [], {}
    coverage = None
    for name in methods.MODELS:
        files = sorted((root / "fits" / name).glob("*/fit.json"))
        fits = [read_json(path) for path in files]
        if publication and name != "linear":
            fits = [fit for fit in fits if fit["seed"] in SEEDS]
        if not fits:
            continue
        required = 1 if name == "linear" else len(SEEDS)
        complete = name == "linear" or (publication and len(fits) == required)
        supports = [{gap: (r["eligible_stays"], r["observed_targets"])
                     for gap, r in fit["by_gap"].items()} for fit in fits]
        if coverage is None:
            coverage = supports[0]
        if any(support != coverage for support in supports):
            raise ValueError("Test support differs between fits.")
        if publication and not complete:
            pending[name] = [fit["seed"] for fit in fits]
            continue
        if any(fit["trainable_parameters"] != fits[0]["trainable_parameters"] for fit in fits):
            raise ValueError("Trainable parameter count changed between fits.")
        resources = {metric: estimate(fit[metric] for fit in fits) for metric in
                     ("peak_training_mib", "peak_inference_mib", "inference_ms_per_window")}
        by_gap = {}
        for gap, (stays, targets) in coverage.items():
            by_gap[gap] = dict(eligible_stays=stays, observed_targets=targets)
            for metric in ("mse", "mae"):
                by_gap[gap][metric] = estimate(fit["by_gap"][gap][metric] for fit in fits)
        included.append(dict(name=name, seeds=[f["seed"] for f in fits if f["seed"] is not None],
                             complete=complete, trainable_parameters=fits[0]["trainable_parameters"],
                             resources=resources, by_gap=by_gap))
    write_json(root / "summary.json", dict(**manifest, methods=included, pending=pending))


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("storage/datasets/P12"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--methods", nargs="+", choices=methods.MODELS, default=list(methods.MODELS))
    cli.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    cli.add_argument("--mask-seed", type=int, default=DEFAULTS["mask_seed"])
    cli.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    cli.add_argument("--max-epochs", type=int, default=DEFAULTS["max_epochs"])
    cli.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    cli.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    cli.add_argument("--hidden-size", type=int, help="Override native widths (pilot).")
    cli.add_argument("--max-windows", type=int, help="Limit windows per split (pilot).")
    args = cli.parse_args(argv)
    if any(v < 1 for v in (args.batch_size, args.max_epochs, args.patience)) or any(
        v is not None and v < 1 for v in (args.hidden_size, args.max_windows)
    ) or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        cli.error("Training limits and learning rate must be positive.")
    if args.mask_seed < 0:
        cli.error("The mask seed must be nonnegative.")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s <= 2**31 for s in args.seeds):
        cli.error("Fit seeds must be distinct integers in [0, 2**31].")
    return args


def run(args):
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA.")
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    cohort = data.load_cohort(args.data, mask_seed=args.mask_seed)
    splits = dict(cohort.splits)
    settings = {key: getattr(args, key) for key in DEFAULTS}
    profile = "publication" if settings == DEFAULTS else "pilot"
    if args.max_windows is not None:
        for i, (name, dataset) in enumerate(splits.items()):
            if len(dataset) > args.max_windows:
                rng = np.random.default_rng(args.mask_seed + i)
                indices = sorted(rng.choice(len(dataset), args.max_windows, replace=False).tolist())
                splits[name] = Subset(dataset, indices)
    split_windows = {name: len(split) for name, split in splits.items()}
    if not all(split_windows.values()):
        raise ValueError(f"An interpolation split has no eligible windows: {split_windows}")
    repo = Path(__file__).resolve().parents[2]
    code = [Path(module.__file__).resolve() for module in (methods, data, _grafiti)]
    code += [Path(__file__).resolve(), repo / "models/DTAMI_C.py", repo / "models/mTAN.py",
             repo / "models/DTAMI_C_Interpolation.py", repo / "layers/mTAN/models.py"]
    manifest = dict(schema_version=1, protocol=profile, settings=settings,
                    source=cohort.provenance, split_windows=split_windows,
                    code_sha256={str(path.relative_to(repo)): digest(path) for path in code},
                    grafiti_upstream=dict(commit=_grafiti.UPSTREAM_REVISION, sha256=_grafiti.SOURCES),
                    default_widths=methods.DEFAULT_WIDTHS, fit_seeds=list(SEEDS),
                    hardware=dict(device=str(device), gpu=torch.cuda.get_device_name(device)
                                  if device.type == "cuda" else None,
                                  gpu_memory_mib=torch.cuda.get_device_properties(device).total_memory/2**20
                                  if device.type == "cuda" else None,
                                  host=platform.node(), cpu_threads=torch.get_num_threads(),
                                  python=platform.python_version(), torch=str(torch.__version__),
                                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
                    validation="Pooled squared error per observed target; minimum over epochs.",
                    timing="Synchronized model prediction only; one discarded warm-up batch.",
                    gpu_memory="Maximum allocated PyTorch tensor memory in MiB (training or inference).")
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "protocol.json"
        if path.exists() and read_json(path) != json.loads(json.dumps(manifest)):
            raise ValueError(f"Run settings, source, code or hardware changed; choose another output: {root}")
        write_json(path, manifest)
        for name in args.methods:
            for seed in ([0] if name == "linear" else args.seeds):
                one_run(name, seed, cohort, splits, args, device, root)
                aggregate(root, manifest)


if __name__ == "__main__":
    run(arguments())
