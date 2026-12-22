from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import torch

from main import ExperimentRunner


def test_explicit_seed_controls_all_rngs() -> None:
    runner = ExperimentRunner(SimpleNamespace(seed=2027))

    assert runner._setup_random_seeds(0) == 2027
    first = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(())),
    )

    assert runner._setup_random_seeds(0) == 2027
    second = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(())),
    )

    assert first == second
    assert runner._setup_random_seeds(1) == 2028


def test_cpu_batch_reduction_skips_cuda_memory_controls(monkeypatch) -> None:
    def forbidden_memory_fraction(*_args, **_kwargs):
        raise AssertionError("CUDA memory controls must not run on CPU")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        forbidden_memory_fraction,
    )
    runner = ExperimentRunner(
        SimpleNamespace(
            batch_size=4,
            test_gpu_memory=0,
            test_train_time=0,
        )
    )

    assert runner._run_with_batch_reduction(lambda: "ok", "smoke") == "ok"
