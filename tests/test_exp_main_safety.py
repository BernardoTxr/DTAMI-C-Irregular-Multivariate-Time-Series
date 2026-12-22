from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import exp.exp_main as exp_main_module
from exp.exp_main import (
    CheckpointReloadError,
    Exp_Main,
    build_validation_evidence,
    require_finite,
)


def bare_experiment(*, checkpoint_required: bool) -> Exp_Main:
    experiment = Exp_Main.__new__(Exp_Main)
    experiment.configs = SimpleNamespace(
        load_checkpoints_test=int(checkpoint_required)
    )
    experiment.device = torch.device("cpu")
    return experiment


def test_strict_checkpoint_reload_records_success(tmp_path: Path) -> None:
    model = nn.Linear(3, 2)
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")

    details = bare_experiment(checkpoint_required=True)._reload_checkpoint(
        nn.Linear(3, 2), tmp_path
    )

    assert details == {
        "required": True,
        "status": "succeeded",
        "succeeded": True,
        "strict": True,
        "source": "pytorch_model.bin",
        "format": "pytorch_model.bin",
        "missing_keys": [],
        "unexpected_keys": [],
    }


@pytest.mark.parametrize(
    ("state", "failed_key"),
    [
        ({"weight": torch.zeros(2, 3)}, "bias"),
        (
            {
                "weight": torch.zeros(2, 3),
                "bias": torch.zeros(2),
                "extra": torch.zeros(1),
            },
            "extra",
        ),
    ],
)
def test_checkpoint_key_mismatch_is_fatal(
    tmp_path: Path, state: dict[str, torch.Tensor], failed_key: str
) -> None:
    torch.save(state, tmp_path / "pytorch_model.bin")

    with pytest.raises(CheckpointReloadError) as raised:
        bare_experiment(checkpoint_required=True)._reload_checkpoint(
            nn.Linear(3, 2), tmp_path
        )

    assert raised.value.details["status"] == "failed"
    assert raised.value.details["succeeded"] is False
    assert failed_key in (
        raised.value.details["missing_keys"]
        + raised.value.details["unexpected_keys"]
    )


def test_missing_checkpoint_is_fatal(tmp_path: Path) -> None:
    with pytest.raises(CheckpointReloadError) as raised:
        bare_experiment(checkpoint_required=True)._reload_checkpoint(
            nn.Linear(3, 2), tmp_path
        )

    assert raised.value.details["status"] == "failed"
    assert raised.value.details["succeeded"] is False


def test_incompatible_checkpoint_tensor_shape_is_fatal(tmp_path: Path) -> None:
    torch.save(
        {"weight": torch.zeros(4, 3), "bias": torch.zeros(2)},
        tmp_path / "pytorch_model.bin",
    )

    with pytest.raises(CheckpointReloadError) as raised:
        bare_experiment(checkpoint_required=True)._reload_checkpoint(
            nn.Linear(3, 2), tmp_path
        )

    assert raised.value.details["status"] == "failed"
    assert raised.value.details["error_type"] == "RuntimeError"


def test_last_observation_path_does_not_require_checkpoint(tmp_path: Path) -> None:
    details = bare_experiment(checkpoint_required=False)._reload_checkpoint(
        nn.Linear(3, 2), tmp_path
    )

    assert details["required"] is False
    assert details["status"] == "not_required"
    assert details["succeeded"] is None
    assert details["source"] is None


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        torch.tensor([1.0, float("-inf")]),
        {"MSE": 0.1, "MAE": float("nan")},
    ],
)
def test_non_finite_metrics_are_rejected(value: object) -> None:
    with pytest.raises(FloatingPointError, match="non-finite"):
        require_finite(value, "metric")


def test_finite_nested_metrics_are_accepted() -> None:
    require_finite(
        {"MSE": 0.1, "MAE": [0.2, 0.3], "loss": torch.tensor(0.4)},
        "metrics",
    )


def test_cpu_runtime_metadata_is_exact_and_json_serializable() -> None:
    metadata = bare_experiment(checkpoint_required=True)._runtime_metadata()
    lock_path = Path(exp_main_module.__file__).resolve().parents[1] / "requirements.lock"
    expected_lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()

    assert metadata["dependency_lock_sha256"] == expected_lock_hash
    assert metadata["hardware"]["execution_device_type"] == "cpu"
    assert metadata["hardware"]["accelerator"] is None
    assert metadata["hardware"]["accelerator_count"] >= 0
    assert metadata["hardware"]["cpu_logical_count"] >= 1
    assert metadata["software"]["dependency_lock_sha256"] == expected_lock_hash
    assert metadata["software"]["installed_packages"]["torch"] == str(
        torch.__version__
    )
    json.dumps(metadata, allow_nan=False)


def test_cuda_runtime_metadata_records_stable_device_and_driver_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties = SimpleNamespace(
        name="Test GPU", total_memory=24 * 1024**3, major=8, minor=9
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: properties)
    monkeypatch.setattr(exp_main_module, "_nvidia_driver_version", lambda: "580.65.06")
    monkeypatch.setattr(exp_main_module, "_installed_package_versions", lambda: {})

    experiment = bare_experiment(checkpoint_required=True)
    experiment.device = torch.device("cuda:0")
    metadata = experiment._runtime_metadata()

    assert metadata["hardware"]["execution_device_type"] == "cuda"
    assert metadata["hardware"]["accelerator"] == "Test GPU"
    assert metadata["hardware"]["accelerator_count"] == 2
    assert metadata["hardware"]["accelerator_total_memory_bytes"] == 24 * 1024**3
    assert metadata["hardware"]["accelerator_compute_capability"] == "8.9"
    assert metadata["software"]["nvidia_driver"] == "580.65.06"


def test_validation_evidence_is_finite_and_validation_only() -> None:
    evidence = build_validation_evidence(
        loss=0.125,
        epoch=2,
        train_stage=1,
        batch_count=3,
        sample_count=6,
        observation_count=21,
        observation_definition="nonzero_target_mask_entries",
    )

    assert evidence["best_validation_loss"] == 0.125
    assert evidence["best_validation_epoch"] == 2
    assert evidence["best_validation_observation_count"] == 21
    assert evidence["validation_split"] == "val"
    assert not any("test" in key for key in evidence)

    with pytest.raises(FloatingPointError):
        build_validation_evidence(
            loss=float("nan"),
            epoch=1,
            train_stage=1,
            batch_count=1,
            sample_count=1,
            observation_count=1,
            observation_definition="nonzero_target_mask_entries",
        )


def test_validation_counts_only_evaluable_target_observations() -> None:
    class ValidationModel(nn.Module):
        def forward(self, y: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
            return {"validation_value": y.mean()}

    class ValidationCriterion:
        def __call__(
            self, validation_value: torch.Tensor, **_: object
        ) -> dict[str, torch.Tensor]:
            return {"loss": validation_value}

    experiment = bare_experiment(checkpoint_required=True)
    experiment.configs.batch_size = 2
    experiment.configs.use_multi_gpu = False
    loader = [
        {
            "x": torch.ones(2, 1),
            "y": torch.tensor([[1.0], [3.0]]),
            "y_mask": torch.tensor([[1.0, 0.0], [1.0, 1.0]]),
        },
        {
            "x": torch.ones(2, 1),
            "y": torch.tensor([[10.0], [20.0]]),
            "y_mask": torch.zeros(2, 2),
        },
    ]

    loss, counts = experiment.vali(
        model_train=ValidationModel(),
        vali_loader=loader,
        criterion=ValidationCriterion(),
        current_epoch=0,
        train_stage=1,
    )

    assert loss == pytest.approx(2.0)
    assert counts == {
        "batch_count": 1,
        "sample_count": 2,
        "observation_count": 3,
        "observation_definition": "nonzero_target_mask_entries",
    }
