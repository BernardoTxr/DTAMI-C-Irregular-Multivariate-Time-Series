"""Repeatable CPU inference benchmark for the controlled experiment.

Weights do not affect these execution paths, so freshly initialized models
are used.  The benchmark includes deterministic test-mask preparation and
model inference, fixes PyTorch's CPU thread count, warms every model, and
reports the median and interquartile range over full test-set passes.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

try:
    from .models import MODEL_LABELS, build_model
    from .run_experiment import (
        HERE,
        MODEL_ORDER,
        PROTOCOL_ID,
        cpu_model,
        evaluate,
        last_observation_one,
        make_dataset,
        set_seed,
    )
except ImportError:  # Direct execution.
    from models import MODEL_LABELS, build_model
    from run_experiment import (
        HERE,
        MODEL_ORDER,
        PROTOCOL_ID,
        cpu_model,
        evaluate,
        last_observation_one,
        make_dataset,
        set_seed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "results" / "reproduced" / "inference_benchmark.json",
    )
    args = parser.parse_args(argv)
    if args.quick:
        args.repeats = min(args.repeats, 2)
        args.warmup = min(args.warmup, 1)
    if args.repeats < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("repeats and threads must be positive; warmup cannot be negative")
    return args


def publication_args(threads: int) -> argparse.Namespace:
    """Namespace shared with the training/evaluation implementation."""

    return argparse.Namespace(
        batch_size=64,
        learning_rate=1e-3,
        epochs=150,
        context_fraction=0.5,
        n_series=640,
        total_points=80,
        noise_std=0.05,
        data_seed=0,
        split_seed=42,
        min_delta=1e-6,
        patience=20,
        beta=0.5,
        hidden_units=32,
        frequency_max=6.0,
        threads=threads,
        quick=False,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    run_args = publication_args(args.threads)

    rows = []
    for model_name in MODEL_ORDER:
        samples: list[float] = []
        if model_name == "last_observation":
            for _ in range(args.warmup):
                last_observation_one(args.seed, run_args, device)
            for _ in range(args.repeats):
                samples.append(
                    last_observation_one(args.seed, run_args, device)[
                        "inference_ms_per_series"
                    ]
                )
            parameters = 0
        else:
            set_seed(args.seed)
            dataset = make_dataset(run_args)
            model = build_model(
                model_name,
                hidden_units=run_args.hidden_units,
                input_size=dataset.input_dim,
                beta=run_args.beta,
                frequency_max=run_args.frequency_max,
            ).to(device)
            for _ in range(args.warmup):
                evaluate(
                    model,
                    dataset,
                    device,
                    run_args.hidden_units,
                    run_args.context_fraction,
                )
            for _ in range(args.repeats):
                samples.append(
                    evaluate(
                        model,
                        dataset,
                        device,
                        run_args.hidden_units,
                        run_args.context_fraction,
                    )["inference_ms_per_series"]
                )
            parameters = sum(parameter.numel() for parameter in model.parameters())

        values = np.asarray(samples, dtype=float)
        rows.append(
            {
                "model": model_name,
                "model_display": MODEL_LABELS[model_name],
                "parameters": parameters,
                "median_ms_per_series": float(np.median(values)),
                "q1_ms_per_series": float(np.quantile(values, 0.25)),
                "q3_ms_per_series": float(np.quantile(values, 0.75)),
                "min_ms_per_series": float(values.min()),
                "max_ms_per_series": float(values.max()),
            }
        )

    payload = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scope": "end-to-end deterministic test-set inference; untrained weights",
        "cpu": cpu_model(),
        "device": str(device),
        "torch_threads": args.threads,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "warmup_passes": args.warmup,
        "measured_passes": args.repeats,
        "test_series_per_pass": 128,
        "quick": args.quick,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

