"""Run the bounded in-distribution DTAMI-C controlled experiment.

The publication protocol trains five seeds of DTAMI-C and three matched
learned baselines, evaluates deterministic last-observation carry-forward,
selects checkpoints using deterministic validation masks, and writes both
per-run and aggregate machine-readable results.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
import sklearn
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t

try:
    from .data import DampedSinusoids
    from .models import DTAMI_C, MODEL_LABELS, build_model
except ImportError:  # Direct execution: python experiments/controlled/run_experiment.py
    from data import DampedSinusoids
    from models import DTAMI_C, MODEL_LABELS, build_model


HERE = Path(__file__).resolve().parent
PROTOCOL_ID = "dtami-c-controlled-v1"
MODEL_ORDER = ("last_observation", "dtami_c", "gru", "gru_time", "ode_rnn")
LEARNED_MODELS = tuple(name for name in MODEL_ORDER if name != "last_observation")


def set_seed(seed: int) -> None:
    """Apply the deterministic policy used by every learned-model run."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_dataset(args: argparse.Namespace) -> DampedSinusoids:
    return DampedSinusoids(
        batch_size=args.batch_size,
        n_series=args.n_series,
        total_points=args.total_points,
        noise_std=args.noise_std,
        data_seed=args.data_seed,
        split_seed=args.split_seed,
    )


def prepared_batches(
    dataset: DampedSinusoids,
    loader: Iterable[torch.Tensor],
    device: torch.device,
    rng: np.random.Generator,
    context_fraction: float,
    *,
    shuffle: bool,
):
    for raw_batch in loader:
        yield dataset.prepare_batch(
            raw_batch,
            context_fraction=context_fraction,
            device=device,
            rng=rng,
            shuffle=shuffle,
        )


def predict(model, batch: dict[str, torch.Tensor], hidden_units: int) -> torch.Tensor:
    batch_size, sequence_length = batch["data"].shape[:2]
    initial_state = torch.zeros(
        batch_size,
        sequence_length,
        hidden_units,
        device=batch["data"].device,
        dtype=batch["data"].dtype,
    )
    return model(
        data=batch["data"],
        timestamps=batch["timestamps"],
        h_0=initial_state,
        context_mask=batch["context_mask"],
    )


@torch.no_grad()
def evaluate(
    model,
    dataset: DampedSinusoids,
    device: torch.device,
    hidden_units: int,
    context_fraction: float,
) -> dict[str, float | int]:
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    n_targets = 0
    n_series = 0
    started = time.perf_counter()
    for batch in prepared_batches(
        dataset,
        dataset.test_dataloader,
        device,
        np.random.default_rng(0),
        context_fraction,
        shuffle=False,
    ):
        output = predict(model, batch, hidden_units)
        mask = batch["target_mask"]
        residual = output[mask] - batch["target_features"][mask]
        squared_error += residual.square().sum().item()
        absolute_error += residual.abs().sum().item()
        n_targets += int(mask.sum().item())
        n_series += int(batch["data"].shape[0])
    elapsed = time.perf_counter() - started
    return {
        "mse": squared_error / n_targets,
        "mae": absolute_error / n_targets,
        "n_targets": n_targets,
        "n_test_series": n_series,
        "inference_ms_per_series": 1000.0 * elapsed / n_series,
    }


@torch.no_grad()
def validation_mse(
    model,
    dataset: DampedSinusoids,
    device: torch.device,
    hidden_units: int,
    context_fraction: float,
) -> float:
    model.eval()
    squared_error = 0.0
    n_targets = 0
    for batch in prepared_batches(
        dataset,
        dataset.val_dataloader,
        device,
        np.random.default_rng(0),
        context_fraction,
        shuffle=False,
    ):
        output = predict(model, batch, hidden_units)
        mask = batch["target_mask"]
        residual = output[mask] - batch["target_features"][mask]
        squared_error += residual.square().sum().item()
        n_targets += int(mask.sum().item())
    if n_targets == 0:
        raise RuntimeError("validation loader is empty; reduce the batch size")
    return squared_error / n_targets


def spectral_recovery(model: DTAMI_C, dataset: DampedSinusoids) -> dict:
    learned_frequencies = (
        model.theta.detach().abs().cpu().numpy() / (2.0 * math.pi)
    )
    learned_decay_rates = -model.log_radius.detach().cpu().numpy()
    true_frequencies = np.asarray(dataset.dataset_params["freqs"], dtype=float)
    true_decay_rates = np.asarray(dataset.dataset_params["lams"], dtype=float)
    cost = np.abs(true_frequencies[:, None] - learned_frequencies[None, :])
    true_indices, learned_indices = linear_sum_assignment(cost)
    return {
        "true_frequencies": true_frequencies.tolist(),
        "matched_frequencies": learned_frequencies[learned_indices].tolist(),
        "frequency_mae": float(cost[true_indices, learned_indices].mean()),
        "true_decay_rates": true_decay_rates[true_indices].tolist(),
        "matched_decay_rates": learned_decay_rates[learned_indices].tolist(),
        "decay_rate_mae": float(
            np.abs(
                true_decay_rates[true_indices]
                - learned_decay_rates[learned_indices]
            ).mean()
        ),
    }


def make_learned_model(
    model_name: str,
    seed: int,
    args: argparse.Namespace,
    dataset: DampedSinusoids,
):
    set_seed(seed)
    return build_model(
        model_name,
        hidden_units=args.hidden_units,
        input_size=dataset.input_dim,
        beta=args.beta,
        frequency_max=args.frequency_max,
    )


def initial_spectral_recovery(seed: int, args: argparse.Namespace) -> dict:
    dataset = make_dataset(args)
    model = make_learned_model("dtami_c", seed, args, dataset)
    return spectral_recovery(model, dataset)


def train_one(
    model_name: str,
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    dataset = make_dataset(args)
    model = make_learned_model(model_name, seed, args, dataset).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    training_rng = np.random.default_rng(seed)

    best_validation = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    train_started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in prepared_batches(
            dataset,
            dataset.train_dataloader,
            device,
            training_rng,
            args.context_fraction,
            shuffle=True,
        ):
            optimizer.zero_grad(set_to_none=True)
            output = predict(model, batch, args.hidden_units)
            loss = model.compute_loss(
                predictions=output,
                target_features=batch["target_features"],
                target_mask=batch["target_mask"],
                metric="mse",
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite loss for {model_name}, seed {seed}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            model.post_step()

        validation = validation_mse(
            model, dataset, device, args.hidden_units, args.context_fraction
        )
        if validation < best_validation - args.min_delta:
            best_validation = validation
            best_epoch = epoch
            stale_epochs = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    train_seconds = time.perf_counter() - train_started
    if best_state is None:
        raise RuntimeError(f"no finite checkpoint for {model_name}, seed {seed}")
    model.load_state_dict(best_state)

    # Warm up Python dispatch and tensor kernels before the audit timing.
    evaluate(model, dataset, device, args.hidden_units, args.context_fraction)
    metrics = evaluate(
        model, dataset, device, args.hidden_units, args.context_fraction
    )
    metrics.update(
        {
            "model": model_name,
            "model_display": MODEL_LABELS[model_name],
            "seed": seed,
            "best_epoch": best_epoch,
            "validation_mse": best_validation,
            "train_seconds": train_seconds,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
    )
    if model_name == "dtami_c":
        metrics["orthogonality_error"] = float(model.orthogonality_error)
        metrics["spectral_recovery"] = spectral_recovery(model, dataset)
    return metrics


@torch.no_grad()
def last_observation_one(
    seed: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """Evaluate causal carry-forward with the deterministic test masks."""

    dataset = make_dataset(args)
    squared_error = 0.0
    absolute_error = 0.0
    n_targets = 0
    n_series = 0
    started = time.perf_counter()
    for batch in prepared_batches(
        dataset,
        dataset.test_dataloader,
        device,
        np.random.default_rng(0),
        args.context_fraction,
        shuffle=False,
    ):
        batch_size, sequence_length, n_features = batch[
            "context_features"
        ].shape
        last = torch.zeros(batch_size, n_features, device=device)
        output = torch.zeros_like(batch["context_features"])
        for step in range(sequence_length):
            observed = batch["context_mask"][:, step]
            last[observed] = batch["context_features"][:, step][observed]
            output[:, step] = last
        mask = batch["target_mask"]
        residual = output[mask] - batch["target_features"][mask]
        squared_error += residual.square().sum().item()
        absolute_error += residual.abs().sum().item()
        n_targets += int(mask.sum().item())
        n_series += batch_size
    return {
        "model": "last_observation",
        "model_display": MODEL_LABELS["last_observation"],
        "seed": seed,
        "best_epoch": 0,
        "validation_mse": None,
        "mse": squared_error / n_targets,
        "mae": absolute_error / n_targets,
        "n_targets": n_targets,
        "n_test_series": n_series,
        "inference_ms_per_series": (
            1000.0 * (time.perf_counter() - started) / n_series
        ),
        "train_seconds": 0.0,
        "parameters": 0,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    summaries = []
    for model_name in MODEL_ORDER:
        selected = [row for row in rows if row["model"] == model_name]
        if not selected:
            continue
        entry = {
            "model": model_name,
            "model_display": MODEL_LABELS[model_name],
            "runs": len(selected),
        }
        for key in (
            "mse",
            "mae",
            "parameters",
            "train_seconds",
            "inference_ms_per_series",
            "orthogonality_error",
        ):
            values = [float(row[key]) for row in selected if key in row]
            if not values:
                continue
            entry[f"{key}_mean"] = float(np.mean(values))
            standard_deviation = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
            entry[f"{key}_std"] = standard_deviation
            if len(values) > 1:
                entry[f"{key}_ci95"] = float(
                    student_t.ppf(0.975, len(values) - 1)
                    * standard_deviation
                    / math.sqrt(len(values))
                )

        recovery = [
            row["spectral_recovery"]
            for row in selected
            if "spectral_recovery" in row
        ]
        for key in ("frequency_mae", "decay_rate_mae"):
            values = [float(item[key]) for item in recovery]
            if values:
                entry[f"{key}_mean"] = float(np.mean(values))
                standard_deviation = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
                entry[f"{key}_std"] = standard_deviation
                if len(values) > 1:
                    entry[f"{key}_ci95"] = float(
                        student_t.ppf(0.975, len(values) - 1)
                        * standard_deviation
                        / math.sqrt(len(values))
                    )

        initial_recovery = [
            row["initial_spectral_recovery"]
            for row in selected
            if "initial_spectral_recovery" in row
        ]
        for key in ("frequency_mae", "decay_rate_mae"):
            values = [float(item[key]) for item in initial_recovery]
            if values:
                entry[f"initial_{key}_mean"] = float(np.mean(values))
                entry[f"initial_{key}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
        summaries.append(entry)
    return summaries


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def implementation_hashes() -> dict[str, str]:
    """Hash source files so results remain auditable before/without Git."""

    paths = [HERE / "data.py", HERE / "models.py", HERE / "run_experiment.py"]
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def protocol_settings(args: argparse.Namespace) -> dict:
    return {
        "seeds": list(args.seeds),
        "models": list(args.models),
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "n_series": args.n_series,
        "total_points": args.total_points,
        "context_fraction": args.context_fraction,
        "noise_std": args.noise_std,
        "data_seed": args.data_seed,
        "split_seed": args.split_seed,
        "threads": args.threads,
        "beta": args.beta,
        "hidden_units": args.hidden_units,
        "frequency_max": args.frequency_max,
        "quick": args.quick,
    }


def _validate_resume(previous: dict, args: argparse.Namespace) -> None:
    old = dict(previous.get("settings", {}))
    new = protocol_settings(args)
    for key, new_value in new.items():
        if key in {"models", "seeds"}:
            continue
        if old.get(key) != new_value:
            raise ValueError(
                f"cannot resume with changed {key}: {old.get(key)!r} != {new_value!r}"
            )


def write_outputs(
    rows: list[dict],
    args: argparse.Namespace,
    device: torch.device,
    previous: dict | None = None,
) -> None:
    for row in rows:
        if row["model"] == "dtami_c" and "initial_spectral_recovery" not in row:
            row["initial_spectral_recovery"] = initial_spectral_recovery(
                int(row["seed"]), args
            )

    settings = protocol_settings(args)
    if previous:
        settings["models"] = sorted(
            set(previous["settings"].get("models", [])) | set(args.models)
        )
        settings["seeds"] = sorted(
            set(previous["settings"].get("seeds", [])) | set(args.seeds)
        )

    payload = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scope": "in-distribution irregular damped sinusoids",
        "device": str(device),
        "cpu": previous.get("cpu", cpu_model()) if previous else cpu_model(),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "implementation_sha256": implementation_hashes(),
        "settings": settings,
        "runs": rows,
        "summary": aggregate(rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        summary = payload["summary"]
        fieldnames = sorted({key for row in summary for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2024, 2029)))
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER)
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--hidden-units", type=int, default=32)
    parser.add_argument("--frequency-max", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-series", type=int, default=640)
    parser.add_argument("--total-points", type=int, default=80)
    parser.add_argument("--context-fraction", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "results" / "reproduced" / "results.json",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if args.quick:
        args.seeds = args.seeds[:1]
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 3)
        args.batch_size = min(args.batch_size, 16)
        args.n_series = min(args.n_series, 128)
        args.total_points = min(args.total_points, 40)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    previous = None
    rows: list[dict] = []
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        _validate_resume(previous, args)
        rows = list(previous.get("runs", []))
    completed = {(row["model"], int(row["seed"])) for row in rows}

    for seed in args.seeds:
        for model_name in args.models:
            # Carry-forward has no parameters, so one deterministic run suffices.
            if model_name == "last_observation" and seed != args.seeds[0]:
                continue
            if (model_name, seed) in completed:
                print(f"skipping completed model={model_name} seed={seed}", flush=True)
                continue
            print(f"running model={model_name} seed={seed}", flush=True)
            if model_name == "last_observation":
                row = last_observation_one(seed, args, device)
            else:
                row = train_one(model_name, seed, args, device)
            rows.append(row)
            print(
                f"  mse={row['mse']:.6f} mae={row['mae']:.6f} "
                f"epoch={row['best_epoch']}",
                flush=True,
            )
            write_outputs(rows, args, device, previous)

    write_outputs(rows, args, device, previous)
    print(f"wrote {args.output}")
    print(f"wrote {args.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
