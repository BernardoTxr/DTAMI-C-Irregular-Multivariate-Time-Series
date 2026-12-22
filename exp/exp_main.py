# Code from: https://github.com/Ladbaby/PyOmniTS
import datetime
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from collections import OrderedDict
from numbers import Real
from pathlib import Path
from typing import Any, Generator

import numpy as np
import torch
from accelerate import load_checkpoint_in_model
from torch import Tensor, optim
from torch.nn import Module
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    LRScheduler,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data.data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.ExpConfigs import ExpConfigs
from utils.globals import accelerator, logger
from utils.metrics import (
    metric,
    metric_classification,
)
from utils.tools import (
    EarlyStopping,
    test_gpu_memory,
    test_params_flop,
    test_train_time,
)

warnings.filterwarnings('ignore')


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _canonical_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed_package_versions() -> dict[str, str]:
    """Return a stable inventory, preserving loaded PyTorch's wheel-local tag."""
    packages: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        try:
            name = distribution.metadata.get("Name")
            version = distribution.version
        except (KeyError, OSError):
            continue
        if name and version:
            packages[_canonical_package_name(str(name))] = str(version)
    # importlib.metadata reports the distribution pin (for example 2.9.1),
    # while torch.__version__ also identifies the loaded CUDA wheel build (for
    # example 2.9.1+cu128). Preserve that suffix as auditable environment
    # evidence; environment_gate compares the base version to requirements.lock.
    packages["torch"] = str(torch.__version__)
    return dict(sorted(packages.items()))


def _dependency_lock_sha256() -> str | None:
    lock_path = REPOSITORY_ROOT / "requirements.lock"
    if not lock_path.is_file():
        return None
    return hashlib.sha256(lock_path.read_bytes()).hexdigest()


def _nvidia_driver_version() -> str | None:
    """Read the host NVIDIA driver without making it a runtime dependency."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    versions = sorted(
        {line.strip() for line in completed.stdout.splitlines() if line.strip()}
    )
    return ",".join(versions) if versions else None


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip() or None
    except OSError:
        pass
    return platform.processor().strip() or None


def _physical_memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _memory_limit_bytes() -> int | None:
    """Return a cgroup memory limit when one is explicitly configured."""
    for path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value and value != "max":
            try:
                return int(value)
            except ValueError:
                continue
    return None


def _cpu_affinity_count() -> int | None:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def build_validation_evidence(
    *,
    loss: float,
    epoch: int,
    train_stage: int,
    batch_count: int,
    sample_count: int,
    observation_count: int,
    observation_definition: str,
) -> dict[str, Any]:
    """Build validation-only evidence for the checkpoint selected by training."""
    require_finite(loss, "best validation loss")
    if min(epoch, train_stage, batch_count, sample_count, observation_count) < 1:
        raise ValueError("validation evidence counts and indices must be positive")
    return {
        "best_validation_loss": float(loss),
        "best_validation_epoch": int(epoch),
        "best_validation_train_stage": int(train_stage),
        "best_validation_batch_count": int(batch_count),
        "best_validation_sample_count": int(sample_count),
        "best_validation_observation_count": int(observation_count),
        "validation_split": "val",
        "validation_loss_reduction": "unweighted_mean_of_evaluable_batch_losses",
        "validation_observation_definition": observation_definition,
    }


def require_finite(value: Any, label: str) -> None:
    """Raise when a numeric metric contains NaN or infinity."""
    if isinstance(value, Tensor):
        if not bool(torch.isfinite(value).all().item()):
            raise FloatingPointError(f"{label} contains a non-finite value")
        return
    if isinstance(value, np.ndarray):
        if not bool(np.isfinite(value).all()):
            raise FloatingPointError(f"{label} contains a non-finite value")
        return
    if isinstance(value, np.generic):
        if not bool(np.isfinite(value)):
            raise FloatingPointError(f"{label} is non-finite")
        return
    if isinstance(value, Real):
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"{label} is non-finite")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, f"{label}[{index}]")


class CheckpointReloadError(RuntimeError):
    """A checkpoint could not be restored under the strict ASOC policy."""

    def __init__(self, message: str, details: dict[str, Any]):
        super().__init__(message)
        self.details = details


class Exp_Main(Exp_Basic):
    def __init__(self, configs: ExpConfigs):
        '''
        Available variables:
        - self.configs
        - self.device
        '''
        super(Exp_Main, self).__init__(configs)

    def _synchronize_device(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _runtime_metadata(self) -> dict:
        cuda_active = self.device.type == "cuda" and torch.cuda.is_available()
        cuda_properties = (
            torch.cuda.get_device_properties(self.device) if cuda_active else None
        )
        dependency_lock_sha256 = _dependency_lock_sha256()
        return {
            "dependency_lock_sha256": dependency_lock_sha256,
            "hardware": {
                "machine": platform.machine(),
                "processor": _cpu_model(),
                "cpu_logical_count": os.cpu_count(),
                "cpu_affinity_count": _cpu_affinity_count(),
                "physical_memory_bytes": _physical_memory_bytes(),
                "memory_limit_bytes": _memory_limit_bytes(),
                "execution_device_type": self.device.type,
                "accelerator": (
                    str(cuda_properties.name) if cuda_properties is not None else None
                ),
                "accelerator_count": (
                    torch.cuda.device_count() if torch.cuda.is_available() else 0
                ),
                "accelerator_total_memory_bytes": (
                    int(cuda_properties.total_memory)
                    if cuda_properties is not None
                    else None
                ),
                "accelerator_compute_capability": (
                    f"{cuda_properties.major}.{cuda_properties.minor}"
                    if cuda_properties is not None
                    else None
                ),
            },
            "software": {
                "python": sys.version.split()[0],
                "python_implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "pytorch": str(torch.__version__),
                "numpy": str(np.__version__),
                "cuda": str(torch.version.cuda) if torch.version.cuda else None,
                "nvidia_driver": _nvidia_driver_version() if cuda_active else None,
                "cudnn": (
                    torch.backends.cudnn.version()
                    if torch.backends.cudnn.is_available()
                    else None
                ),
                "torch_deterministic_algorithms": (
                    torch.are_deterministic_algorithms_enabled()
                ),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "dependency_lock_sha256": dependency_lock_sha256,
                "installed_packages": _installed_package_versions(),
            },
        }

    def _artifact_metrics(self, model: Module) -> dict:
        unwrapped_model = accelerator.unwrap_model(model)
        hook = getattr(unwrapped_model, "artifact_metrics", None)
        if not callable(hook):
            return {}
        metrics = hook()
        if not isinstance(metrics, dict):
            raise TypeError("artifact_metrics() must return a dictionary")
        require_finite(metrics, "artifact metrics")
        return metrics

    def _reload_checkpoint(
        self, model: Module, checkpoint_dir: Path
    ) -> dict[str, Any]:
        """Restore a test checkpoint and return machine-readable evidence."""
        required = bool(self.configs.load_checkpoints_test)
        if not required:
            return {
                "required": False,
                "status": "not_required",
                "succeeded": None,
                "strict": None,
                "source": None,
                "format": None,
                "missing_keys": [],
                "unexpected_keys": [],
            }

        checkpoint_file = checkpoint_dir / "pytorch_model.bin"
        checkpoint_format = (
            "pytorch_model.bin" if checkpoint_file.is_file() else "sharded"
        )
        checkpoint_source = (
            checkpoint_file.name if checkpoint_file.is_file() else "."
        )
        details: dict[str, Any] = {
            "required": True,
            "status": "failed",
            "succeeded": False,
            "strict": True,
            "source": checkpoint_source,
            "format": checkpoint_format,
            "missing_keys": [],
            "unexpected_keys": [],
        }

        try:
            if checkpoint_file.is_file():
                original_state_dict = self._get_state_dict(checkpoint_file)
                model_keys = set(model.state_dict())
                checkpoint_keys = set(original_state_dict)
                details["missing_keys"] = sorted(model_keys - checkpoint_keys)
                details["unexpected_keys"] = sorted(checkpoint_keys - model_keys)
                if details["missing_keys"] or details["unexpected_keys"]:
                    raise RuntimeError(
                        "checkpoint keys do not exactly match the model state"
                    )
                model.load_state_dict(original_state_dict, strict=True)
            else:
                load_checkpoint_in_model(
                    model,
                    checkpoint_dir,
                    strict=True,
                )
        except Exception as error:
            details["error_type"] = type(error).__name__
            details["error"] = str(error)
            raise CheckpointReloadError(
                f"Failed to strictly reload checkpoint from {checkpoint_dir}",
                details,
            ) from error

        details["status"] = "succeeded"
        details["succeeded"] = True
        return details

    def _update_run_metadata(self, run_dir: Path, updates: dict) -> None:
        if not accelerator.is_main_process:
            return
        metadata_path = run_dir / "run_metadata.json"
        payload = {}
        if metadata_path.exists():
            try:
                with metadata_path.open("r", encoding="utf-8") as stream:
                    payload = json.load(stream)
            except (json.JSONDecodeError, OSError):
                payload = {}
        updates = dict(updates)
        phase_peak_fields = (
            "training_peak_allocated_memory",
            "inference_peak_allocated_memory",
        )
        for field in phase_peak_fields:
            new_peak = updates.get(field)
            old_peak = payload.get(field)
            if isinstance(new_peak, (int, float)) and isinstance(old_peak, (int, float)):
                updates[field] = max(new_peak, old_peak)
            elif new_peak is None and isinstance(old_peak, (int, float)):
                updates.pop(field, None)
        phase_peaks = [
            value
            for field in phase_peak_fields
            for value in (payload.get(field), updates.get(field))
            if isinstance(value, (int, float))
        ]
        legacy_peaks = [
            value
            for value in (
                payload.get("peak_allocated_memory"),
                updates.get("peak_allocated_memory"),
            )
            if isinstance(value, (int, float))
        ]
        if phase_peaks:
            updates["peak_allocated_memory"] = max(phase_peaks)
        elif legacy_peaks:
            updates["peak_allocated_memory"] = max(legacy_peaks)
        else:
            updates.pop("peak_allocated_memory", None)
        new_status = str(updates.get("run_status", ""))
        old_status = str(payload.get("run_status", ""))
        if old_status.startswith("failed") and not new_status.startswith("failed"):
            updates = dict(updates)
            updates.pop("run_status", None)
        payload.update(updates)
        temporary_path = metadata_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        temporary_path.replace(metadata_path)

    def _build_model(self) -> Module:
        # dynamically import the desired model class
        model_module = importlib.import_module("models." + self.configs.model_name)
        model = model_module.Model(self.configs)
        return model

    def _get_data(self, flag: str) -> tuple[Dataset, DataLoader]:
        data_set, data_loader = data_provider(self.configs, flag)
        return data_set, data_loader

    def _select_optimizer(self, model: Module) -> optim.Optimizer:
        model_optim = optim.Adam(model.parameters(), lr=self.configs.learning_rate)
        return model_optim

    def _select_lr_scheduler(self, optimizer: optim.Optimizer) -> LRScheduler:
        # Initialize scheduler based on configs.lradj
        if self.configs.lr_scheduler == 'ExponentialDecayLR':
            '''
            Originally named as 'type1'
            '''
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 0.5 ** epoch)
        elif self.configs.lr_scheduler == 'ManualMilestonesLR':
            '''
            Originally named as 'type2'
            '''
            from lr_schedulers.ManualMilestonesLR import ManualMilestonesLR

            # Convert 1-based epochs to 0-based
            user_milestones = {2:5e-5, 4:1e-5, 6:5e-6, 8:1e-6, 10:5e-7, 15:1e-7, 20:5e-8}
            milestones = {k-1: v for k, v in user_milestones.items()}
            scheduler = ManualMilestonesLR(optimizer, milestones)
        elif self.configs.lr_scheduler == 'DelayedStepDecayLR':
            '''
            Originally named as 'type3'
            '''
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 2 else (0.8 ** (epoch - 2)))
        elif self.configs.lr_scheduler == 'CosineAnnealingLR':
            '''
            Originally named as 'cosine'
            '''
            scheduler = CosineAnnealingLR(optimizer, T_max=self.configs.train_epochs, eta_min=0.0)
        elif self.configs.lr_scheduler == "MultiStepLR":
            '''
            Configured following CSDI
            '''
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[0.75 * self.configs.train_epochs, 0.9 * self.configs.train_epochs], gamma=self.configs.lr_scheduler_gamma
            )
        else:
            logger.exception(f"Unknown lr scheduler '{self.configs.lr_scheduler}'", stack_info=True)
            exit(1)

        return scheduler

    def _select_criterion(self) -> Module:
        # dynamically import the desired loss function
        loss_module = importlib.import_module("loss_fns." + self.configs.loss)
        criterion = loss_module.Loss(self.configs)
        return criterion

    def _get_state_dict(self, path: Path) -> OrderedDict:
        '''
        Fix model state dict errors
        '''
        logger.info(f"Loading model checkpoint from {path}")
        state_dict = torch.load(path, map_location=self.device)
        new_state_dict = OrderedDict()
        if_fixed = False
        for key, value in state_dict.items():
            # you may insert modifications to the key and value here
            if 's4' in key and (('B' in key or 'P' in key or 'w' in key) and ('weight' not in key)):
                # S4 layer don't need to load these weights
                if_fixed = True
                continue
            new_state_dict[key] = value.contiguous()
        if if_fixed:
            logger.warning("Automatically fixed model state dict errors. It may cause unexpected behavior!")
        return new_state_dict

    def _check_model_outputs(self, batch:dict, outputs:dict) -> None:
        '''
        Perform necessary checks on model's outputs
        '''
        # check if the data type is dict
        if type(outputs) is not dict:
            logger.exception(f"Expect model's forward function to return dict. Current output's data type is {type(outputs)}.", stack_info=True)
            exit(1)

        if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
            # check if outputs' true is the the same as input dataset's y
            if "true" in outputs.keys() and not torch.equal(batch["y"], outputs["true"]):
                logger.warning(f"Model's outputs['true'] is not equal to input's batch['y']. Please confirm that you are not using input's batch['y'] as ground truth. This is expected in some models such as diffusion.")
        elif self.configs.task_name in ["classification"]:
            if "true_class" in outputs.keys():
                # check if outputs' true_class is the the same as input dataset's y_class
                if not torch.equal(batch["y_class"], outputs["true_class"]):
                    logger.warning(f"Model's outputs['true_class'] is not equal to input's batch['y_class']. Please confirm that you are not using input's batch['y_class'] as ground truth.")

    def _merge_gathered_dicts(self, dicts: list[dict]) -> dict:
        '''
        manually merge list of dictionary gathered when testing
        accelerate.gather_for_metrics may have unexpected behavior, thus merge manually instead
        '''
        merged_dict = {}
        keys_not_returned = []
        for d in dicts:
            for key, tensor in d.items():
                if type(tensor).__name__ != "Tensor":
                    # skip value that is not PyTorch Tensor
                    if key not in keys_not_returned:
                        keys_not_returned.append(key)
                        logger.warning(f"{key=} will not be gathered for metric calculation in test, since its value has data type '{type(tensor).__name__}', which is not 'Tensor'")
                    continue
                if key in merged_dict:
                    merged_dict[key] = torch.cat((merged_dict[key], tensor.detach().cpu()), dim=0)
                else:
                    merged_dict[key] = tensor.detach().cpu()
        return merged_dict

    def vali(
        self, 
        model_train: Module, 
        vali_loader: DataLoader, 
        criterion: Module, 
        current_epoch: int,
        train_stage: int
    ) -> tuple[float, dict[str, int | str]]:
        total_loss = []
        validation_batch_count = 0
        validation_sample_count = 0
        validation_observation_count = 0
        validation_observation_definition = "samples_without_target_mask"
        model_train.eval()
        with torch.no_grad():
            with tqdm(total=len(vali_loader), leave=False, desc="Validating") as it:
                batch: dict[str, Tensor] # type hints
                for i, batch in enumerate(vali_loader):
                    # warn if the size does not match
                    if batch[next(iter(batch))].shape[0] != self.configs.batch_size and current_epoch == 0:
                        logger.warning(f"Exp_Main.vali(): Batch No.{i} out of [0~{len(vali_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                    if "y_mask" in batch.keys():
                        if torch.sum(batch["y_mask"]).item() == 0:
                            if current_epoch == 0:
                                logger.warning(f"Exp_Main.vali(): Batch No.{i} out of [0~{len(vali_loader) - 1}] has no evaluation point (inferred from y_mask), thus skipping")
                            continue
                    if not self.configs.use_multi_gpu:
                        batch = {k: v.to(self.device) for k, v in batch.items()}

                    # some model's forward function return different values in "train", "val", "test", they can use `exp_stage` as argument to distinguish
                    outputs: dict[str, Tensor] = model_train(
                        **batch,
                        exp_stage="val",
                        train_stage=train_stage,
                        current_epoch=current_epoch
                    )

                    loss: Tensor = criterion(
                        **outputs,
                        exp_stage="val",
                        train_stage=train_stage,
                        current_epoch=current_epoch,
                        model=model_train
                    )["loss"]
                    require_finite(loss, "validation loss")
                    total_loss.append(loss.item())
                    validation_batch_count += 1
                    validation_sample_count += int(
                        batch[next(iter(batch))].shape[0]
                    )
                    validation_observation_count += (
                        int(torch.count_nonzero(batch["y_mask"]).item())
                        if "y_mask" in batch
                        else int(batch[next(iter(batch))].shape[0])
                    )
                    if "y_mask" in batch:
                        validation_observation_definition = (
                            "nonzero_target_mask_entries"
                        )

                    if accelerator.is_main_process:
                        # update only in main process
                        it.update()
                        it.set_postfix(loss=f"{loss.item():.2e}")
        total_loss = np.average(total_loss)
        require_finite(total_loss, "mean validation loss")
        model_train.train()
        return float(total_loss), {
            "batch_count": validation_batch_count,
            "sample_count": validation_sample_count,
            "observation_count": validation_observation_count,
            "observation_definition": validation_observation_definition,
        }

    def train(self) -> None:
        logger.info('>>>>>>> training start <<<<<<<')
        path = Path(self.configs.checkpoints) / self.configs.dataset_name / self.configs.dataset_id / self.configs.model_name / self.configs.model_id / f"{self.configs.seq_len}_{self.configs.pred_len}" / self.configs.subfolder_train / f"iter{self.configs.itr_i}"
        if (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
            import wandb

        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        # model initialized after dataset to obtain possible dynamic information from dataset (e.g., seq_len_max_irr)
        model_train = self._build_model()
        total_parameters = sum(parameter.numel() for parameter in model_train.parameters())
        trainable_parameters = sum(
            parameter.numel()
            for parameter in model_train.parameters()
            if parameter.requires_grad
        )
        self._update_run_metadata(
            path,
            {
                "schema_version": 1,
                "run_status": "training",
                "total_parameters": total_parameters,
                "trainable_parameters": trainable_parameters,
                **self._runtime_metadata(),
            },
        )
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        optimizer_steps = 0
        stopping_epoch = 0
        training_elapsed_ms = 0.0
        validation_events = 0
        best_validation_evidence: dict[str, Any] = {}

        model_optim = self._select_optimizer(model_train)
        lr_scheduler = self._select_lr_scheduler(model_optim)
        criterion = self._select_criterion()

        if not self.configs.sweep:
            train_loader, vali_loader, model_train, model_optim = accelerator.prepare(
                train_loader, vali_loader, model_train, model_optim
            )
            accelerator.register_for_checkpointing(model_optim)
        else:
            model_train, model_optim = accelerator.prepare(
                model_train, model_optim
            )

        # Save initial states
        initial_optimizer_state = model_optim.state_dict()
        initial_scheduler_state = lr_scheduler.state_dict()

        if not self.configs.use_multi_gpu:
            model_train = model_train.to(self.device)

        for train_stage in range(1, self.configs.n_train_stages + 1):
            early_stopping = EarlyStopping(patience=self.configs.patience, verbose=True)
            logger.info(f"Train stage {train_stage}/{self.configs.n_train_stages} starts.")
            for epoch in tqdm(range(self.configs.train_epochs), desc="Epochs"):
                stopping_epoch = epoch + 1
                train_loss = []
                model_train.train()
                self._synchronize_device()
                epoch_training_started = time.perf_counter()
                with tqdm(total=len(train_loader), leave=False, desc="Training") as it:
                    batch: dict[str, Tensor] # type hints
                    for i, batch in enumerate(train_loader):
                        # warn if the size does not match
                        if batch[next(iter(batch))].shape[0] != self.configs.batch_size and epoch == 0:
                            logger.warning(f"Exp_Main.train(): Batch No.{i} out of [0~{len(train_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                        if "y_mask" in batch.keys():
                            if torch.sum(batch["y_mask"]).item() == 0:
                                if epoch == 0:
                                    logger.warning(f"Exp_Main.train(): Batch No.{i} out of [0~{len(train_loader) - 1}] has no evaluation point (inferred from y_mask), thus skipping")
                                continue
                        model_optim.zero_grad()
                        if not self.configs.use_multi_gpu:
                            batch = {k: v.to(self.device) for k, v in batch.items()}

                        outputs: dict[str, Tensor] = model_train(
                            **batch,
                            exp_stage="train",
                            train_stage=train_stage,
                            current_epoch=epoch
                        )

                        # check model's outputs only in the first iteration
                        if i == 0 and epoch == 0:
                            self._check_model_outputs(batch, outputs)
                        
                        loss: Tensor = criterion(
                            **outputs,
                            exp_stage="train",
                            train_stage=train_stage,
                            current_epoch=epoch,
                            model=model_train
                        )["loss"]

                        try:
                            require_finite(loss, "training loss")
                        except FloatingPointError:
                            self._update_run_metadata(
                                path,
                                {
                                    "run_status": "failed_non_finite_train_loss",
                                    "failure_type": "FloatingPointError",
                                    "non_finite_stage": "train",
                                    "stopping_epoch": stopping_epoch,
                                },
                            )
                            raise

                        train_loss.append(loss.item())

                        if accelerator.is_main_process:
                            # update progress bar only in main process
                            it.update()
                            it.set_postfix(loss=f"{loss.item():.2e}")

                        if self.configs.sweep:
                            loss.backward(retain_graph=self.configs.retain_graph)
                        else:
                            accelerator.backward(loss, retain_graph=self.configs.retain_graph)
                        if self.configs.task_name == "classification":
                            clip_grad_norm_(model_train.parameters(), max_norm=4.0)
                        model_optim.step()
                        unwrapped_model = accelerator.unwrap_model(model_train)
                        post_step = getattr(unwrapped_model, "post_step", None)
                        if post_step is not None:
                            post_step()
                        optimizer_steps += 1

                self._synchronize_device()
                training_elapsed_ms += (
                    time.perf_counter() - epoch_training_started
                ) * 1000.0

                if not train_loss:
                    self._update_run_metadata(
                        path,
                        {
                            "run_status": "failed_missing_train_loss",
                            "failure_type": "RuntimeError",
                            "non_finite_stage": "train",
                            "stopping_epoch": stopping_epoch,
                        },
                    )
                    raise RuntimeError("training produced no evaluable losses")
                require_finite(np.mean(train_loss), "mean training loss")
                # DEBUG: state saving is disabled to minimize disk write time
                # save the state of optimizer
                # if not self.configs.sweep:
                #     accelerator.save_state(safe_serialization=False)

                # validation
                if epoch % self.configs.val_interval == 0:
                    try:
                        vali_loss, validation_counts = self.vali(
                            model_train=model_train,
                            vali_loader=vali_loader,
                            criterion=criterion,
                            current_epoch=epoch,
                            train_stage=train_stage,
                        )
                    except FloatingPointError:
                        self._update_run_metadata(
                            path,
                            {
                                "run_status": "failed_non_finite_validation_loss",
                                "failure_type": "FloatingPointError",
                                "non_finite_stage": "validation",
                                "stopping_epoch": stopping_epoch,
                            },
                        )
                        raise
                    previous_best_score = early_stopping.best_score
                    early_stopping(vali_loss, model_train, path)
                    validation_events += 1
                    checkpoint_updated = (
                        previous_best_score is None
                        or (
                            early_stopping.best_score is not None
                            and early_stopping.best_score > previous_best_score
                        )
                    )
                    if checkpoint_updated:
                        best_validation_evidence = build_validation_evidence(
                            loss=vali_loss,
                            epoch=epoch + 1,
                            train_stage=train_stage,
                            batch_count=validation_counts["batch_count"],
                            sample_count=validation_counts["sample_count"],
                            observation_count=validation_counts["observation_count"],
                            observation_definition=str(
                                validation_counts["observation_definition"]
                            ),
                        )
                    self._update_run_metadata(
                        path,
                        {
                            "latest_validation_loss": float(vali_loss),
                            "validation_events": validation_events,
                            **best_validation_evidence,
                        },
                    )
                    if (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
                        wandb.log({
                            "loss_train": np.mean(train_loss),
                            "loss_val": vali_loss,
                            "loss_val_best": -early_stopping.best_score
                        })
                    if early_stopping.early_stop:
                        logger.info("Early stopping")
                        accelerator.set_trigger()
                elif (self.configs.wandb and accelerator.is_main_process) or self.configs.sweep:
                    wandb.log({
                        "loss_train": np.mean(train_loss),
                    })

                lr_scheduler.step()
                logger.debug(f'Updating learning rate to {lr_scheduler.get_last_lr()[0]:.6e}')
                if accelerator.check_trigger():
                    accelerator.wait_for_everyone()
                    break

            # Reset optimizer, scheduler
            model_optim.load_state_dict(initial_optimizer_state)
            lr_scheduler.load_state_dict(initial_scheduler_state)

        training_peak_allocated_memory = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            training_peak_allocated_memory = torch.cuda.max_memory_allocated(self.device)
        self._update_run_metadata(
            path,
            {
                "run_status": "trained",
                "stopping_epoch": stopping_epoch,
                "optimizer_steps": optimizer_steps,
                "training_ms_per_iteration": (
                    training_elapsed_ms / optimizer_steps
                    if optimizer_steps
                    else None
                ),
                "training_peak_allocated_memory": training_peak_allocated_memory,
                "peak_allocated_memory_unit": "bytes",
                "validation_events": validation_events,
                **best_validation_evidence,
                **self._artifact_metrics(model_train),
            },
        )

    def test(self) -> None:
        logger.info('>>>>>>> testing start <<<<<<<')

        # convert task_name to task_key for storage folder naming
        task_key_mapping = {
            "short_term_forecast": "forecasting",
            "long_term_forecast": "forecasting",
        }
        if self.configs.test_flop:
            self.configs.batch_size = 1
            logger.debug("batch_size automatically overwritten to 1.")
            test_params_flop(
                model=self._build_model().to(self.device), 
                x_shape=(self.configs.seq_len,self.configs.enc_in),
                model_id=self.configs.model_id,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name
            )
            exit(0)

        if self.configs.test_train_time:
            self.configs.batch_size = 32
            logger.debug("batch_size automatically overwritten to 32.")
            train_data, train_loader = self._get_data(flag='train')
            test_train_time(
                model=self._build_model().to(self.device), 
                dataloader=train_loader,
                criterion=self._select_criterion(),
                model_id=self.configs.model_id,
                dataset_name=self.configs.dataset_name,
                gpu=self.configs.gpu_id,
                seq_len=self.configs.seq_len,
                pred_len=self.configs.pred_len,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name,
                retain_graph=self.configs.retain_graph
            )
            exit(0)

        if self.configs.test_gpu_memory:
            self.configs.batch_size = 32
            logger.debug("batch_size automatically overwritten to 32.")
            train_data, train_loader = self._get_data(flag='train')
            batch = next(iter(train_loader))
            batch = {k: v.to(self.device) for k, v in batch.items()}
            model = self._build_model().to(self.device).train()
            test_gpu_memory(
                model=model,
                batch=batch,
                model_id=self.configs.model_id,
                dataset_name=self.configs.dataset_name,
                gpu=self.configs.gpu_id,
                seq_len=self.configs.seq_len,
                pred_len=self.configs.pred_len,
                task_key=task_key_mapping[self.configs.task_name] if self.configs.task_name in task_key_mapping.keys() else self.configs.task_name
            )
            exit(0)

        if self.configs.test_dataset_statistics:
            _, data_loader = self._get_data(flag='test_all')
            n_observations_raw = 0
            n_observations_all = 0
            logger.info(f"""Testing Dataset '{self.configs.dataset_name}':
            - seq_len={self.configs.seq_len}
            - pred_len={self.configs.pred_len}
            - batch_size={self.configs.batch_size}
            - collate_fn='{self.configs.collate_fn}'""")
            logger.warning("Make sure seq_len and pred_len are correctly set.")
            for batch in tqdm(data_loader):
                n_observations_raw += np.sum(batch["x_mask"].detach().cpu().numpy())
                n_observations_raw += np.sum(batch["y_mask"].detach().cpu().numpy())
                n_observations_all += np.sum(np.ones_like(batch["x_mask"].detach().cpu().numpy()))
                n_observations_all += np.sum(np.ones_like(batch["y_mask"].detach().cpu().numpy()))

            logger.info(f"No. observations (raw): {n_observations_raw}")
            logger.info(f"No. observations (all): {n_observations_all}")
            exit(0)

        # test_all will test the model on all available sets (train, val, test). Needs to be supported by the dataset
        flag = "test_all" if self.configs.test_all else "test"
        test_data, test_loader = self._get_data(flag=flag)

        # find model checkpoint path
        checkpoint_location: Path = None
        actual_itrs = 1
        if self.configs.checkpoints_test is None:
            # by default, if checkpoints_test is not given, it tries to load the latest corresponding checkpoint
            checkpoint_location = Path(self.configs.checkpoints) / self.configs.dataset_name / self.configs.dataset_id / self.configs.model_name / self.configs.model_id / f"{self.configs.seq_len}_{self.configs.pred_len}"
            try:
                # first, find the latest one based on timestamp in name
                child_folders = [(entry.name, entry) for entry in checkpoint_location.iterdir() if entry.is_dir()]
                if len(child_folders) == 0:
                    logger.exception(f"No folder under '{checkpoint_location}' matches the model_id '{self.configs.model_id}'.", stack_info=True)
                    logger.exception(f"Tips: Failed to infer the latest checkpoint folder. Please manually provide the checkpoints_test argument pointing to the folder of checkpoint file")
                    exit(1)
                latest_folder: str = sorted(child_folders, key=lambda item: datetime.datetime.strptime(item[0], "%Y_%m%d_%H%M"))[-1][1].name
                checkpoint_location = checkpoint_location / latest_folder
                self.configs.subfolder_train = latest_folder
                # then find the latest iter
                actual_itrs = len([entry.name for entry in checkpoint_location.iterdir() if entry.is_dir()])
            except Exception as e:
                logger.exception(f"{e}", stack_info=True)
                logger.exception(f"Tips: Failed to infer the latest checkpoint folder. Please manually provide the checkpoints_test argument pointing to the folder of checkpoint file")
                exit(1)

        # test on all iters' checkpoints
        for itr_i in range(actual_itrs):
            if self.configs.checkpoints_test is None:
                checkpoint_location_itr = checkpoint_location / f"iter{itr_i}"
            else:
                checkpoint_location_itr = Path(self.configs.checkpoints_test)

            model_test = self._build_model().eval()
            total_parameters = sum(
                parameter.numel() for parameter in model_test.parameters()
            )
            trainable_parameters = sum(
                parameter.numel()
                for parameter in model_test.parameters()
                if parameter.requires_grad
            )
            # Model state must be restored before accelerator.prepare().
            try:
                checkpoint_reload = self._reload_checkpoint(
                    model_test, checkpoint_location_itr
                )
            except CheckpointReloadError as error:
                if checkpoint_location_itr.is_dir():
                    self._update_run_metadata(
                        checkpoint_location_itr,
                        {
                            "run_status": "failed_checkpoint_reload",
                            "failure_type": type(error).__name__,
                            "checkpoint_reload": error.details,
                        },
                    )
                raise

            self._update_run_metadata(
                checkpoint_location_itr,
                {"checkpoint_reload": checkpoint_reload},
            )

            model_test, test_loader = accelerator.prepare(model_test, test_loader)
            if not self.configs.use_multi_gpu:
                model_test = model_test.to(self.device)

            # create folder for test results
            subfolder_eval = f'eval_{datetime.datetime.now().strftime("%Y_%m%d_%H%M")}'
            folder_path = checkpoint_location_itr / subfolder_eval
            folder_path.mkdir(exist_ok=True)
            logger.info(f"Testing results will be saved under {folder_path}")
            self._update_run_metadata(
                checkpoint_location_itr,
                {
                    "schema_version": 1,
                    "run_status": "evaluating",
                    "total_parameters": total_parameters,
                    "trainable_parameters": trainable_parameters,
                    "checkpoint_reload": checkpoint_reload,
                    **self._runtime_metadata(),
                },
            )
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)

            # dictionary holding input and output data
            array_dict: dict[str, list[np.ndarray] | np.ndarray] = {}
            if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
                input_tensor_names = ["x", "y", "x_mask", "y_mask", "sample_ID"]
                output_tensor_names = ["pred"]
            elif self.configs.task_name in ["classification"]:
                input_tensor_names = ["x", "y_class", "x_mask", "y_mask", "sample_ID"]
                output_tensor_names = ["pred_class"]
            else:
                raise NotImplementedError()

            for tensor_name in input_tensor_names + output_tensor_names:
                array_dict[tensor_name] = []

            # try to recover from cache saved by save_cache_arrays, if any
            cache_folder = checkpoint_location_itr / "cache"
            n_cache_batches = 0
            if cache_folder.exists():
                logger.warning(f"Trying to recover the testing process using cache files in {cache_folder}")
                for tensor_name in output_tensor_names:
                    cache_file_path = cache_folder / f"output_{tensor_name}.npy"
                    if cache_file_path.exists():
                        cache_array = np.load(cache_file_path)
                        n_cache_samples = cache_array.shape[0]
                        # overwrite init content with cache
                        array_dict[tensor_name] = [cache_array[i:i + self.configs.batch_size] for i in range(0, n_cache_samples, self.configs.batch_size)] # ndarray -> list[ndarray]
                    else:
                        logger.error(f"Cache file for {tensor_name} not found. You may encounter unexpected error if proceed!")
                n_cache_batches = len(array_dict[tensor_name])

            recovered_from_cache = n_cache_batches > 0
            warmup_batches = 0
            timing_protocol = "cache_recovery_no_timing"
            if not recovered_from_cache:
                try:
                    warmup_batch = next(iter(test_loader))
                except StopIteration as error:
                    raise RuntimeError("test loader produced no warm-up batch") from error
                if not self.configs.use_multi_gpu:
                    warmup_batch = {
                        key: value.to(self.device)
                        for key, value in warmup_batch.items()
                    }
                with torch.no_grad():
                    model_test(**warmup_batch, exp_stage="test")
                self._synchronize_device()
                warmup_batches = 1
                timing_protocol = "one_warmup_batch_then_full_test_loop"
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(self.device)

            inference_samples = 0
            self._synchronize_device()
            inference_started = time.perf_counter()
            with torch.no_grad():
                batch: dict[str, Tensor] # type hints
                for i, batch in tqdm(enumerate(test_loader), total=len(test_loader), leave=False, desc="Testing"):
                    if n_cache_batches > 0:
                        # recovering from cache. append input batch and skip it, such that model don't have to inference again.
                        batch_all: list[dict] = accelerator.gather_for_metrics([batch])
                        batch_all: dict = self._merge_gathered_dicts(batch_all)
                        for tensor_name in input_tensor_names:
                            if tensor_name in batch_all.keys():
                                array_dict[tensor_name].append(batch_all[tensor_name].detach().cpu().numpy())
                        n_cache_batches -= 1
                        continue
                    # warn if the size does not match
                    if batch[next(iter(batch))].shape[0] != self.configs.batch_size:
                        logger.warning(f"Exp_Main.test(): Batch No.{i} out of [0~{len(test_loader) - 1}] has an actual batch_size={batch[next(iter(batch))].shape[0]}, which is not the same as --batch_size {self.configs.batch_size}")
                        # continue
                    if not self.configs.use_multi_gpu:
                        batch = {k: v.to(self.device) for k, v in batch.items()}

                    outputs: dict[str, Tensor] = model_test(
                        **batch,
                        exp_stage="test"
                    )
                    inference_samples += batch[next(iter(batch))].shape[0]

                    # check model's outputs only in the first iteration
                    if i == 0 and itr_i == 0:
                        self._check_model_outputs(batch, outputs)

                    batch_all: list[dict] = accelerator.gather_for_metrics([batch])
                    batch_all: dict = self._merge_gathered_dicts(batch_all)
                    outputs_all: list[dict] = accelerator.gather_for_metrics([outputs])
                    outputs_all: dict = self._merge_gathered_dicts(outputs_all)

                    for tensor_name in input_tensor_names:
                        if tensor_name in batch_all.keys():
                            array_dict[tensor_name].append(batch_all[tensor_name].detach().cpu().numpy())
                    for tensor_name in output_tensor_names:
                        if tensor_name in outputs_all.keys():
                            array_dict[tensor_name].append(outputs_all[tensor_name].detach().cpu().numpy())

                    if self.configs.save_cache_arrays:
                        # save intermediate model outputs, to enable recovery from interruption
                        cache_folder.mkdir(exist_ok=True)
                        for tensor_name in output_tensor_names:
                            if len(array_dict[tensor_name]) > 0:
                                np.save(
                                    cache_folder / f"output_{tensor_name}.npy",
                                    np.concatenate(array_dict[tensor_name], axis=0)
                                )
                        logger.debug(f"Model outputs saved into cache folder {cache_folder}")

            self._synchronize_device()
            inference_elapsed_ms = (
                time.perf_counter() - inference_started
            ) * 1000.0
            for tensor_name in input_tensor_names + output_tensor_names:
                if len(array_dict[tensor_name]) > 0:
                    array_dict[tensor_name] = np.concatenate(array_dict[tensor_name], axis=0)
                else:
                    array_dict[tensor_name] = None # reset to default value for metric calculation

            metrics = None
            if self.configs.task_name in ["short_term_forecast", "long_term_forecast", "imputation"]:
                metrics = metric(**array_dict)
                if (self.configs.wandb and accelerator.is_main_process and self.configs.is_training) or self.configs.sweep:
                    import wandb
                    wandb.log({
                        "loss_test": np.mean(metrics["MSE"]),
                    })
            elif self.configs.task_name in ["classification"]:
                metrics = metric_classification(
                    **array_dict,
                    n_classes=self.configs.n_classes
                )
                if (self.configs.wandb and accelerator.is_main_process and self.configs.is_training) or self.configs.sweep:
                    import wandb
                    wandb.log({
                        "loss_test": np.mean(metrics["Accuracy"]),
                    })

            if metrics is None:
                self._update_run_metadata(
                    checkpoint_location_itr,
                    {
                        "run_status": "failed_invalid_test_metric",
                        "failure_type": "RuntimeError",
                    },
                )
                raise RuntimeError("test metric computation returned no metrics")

            try:
                require_finite(metrics, "test metrics")
            except FloatingPointError:
                self._update_run_metadata(
                    checkpoint_location_itr,
                    {
                        "run_status": "failed_non_finite_test_metric",
                        "failure_type": "FloatingPointError",
                        "non_finite_stage": "test",
                    },
                )
                raise

            # convert NumPy scalar values before saving to JSON
            for key, value in metrics.items():
                if isinstance(value, np.generic):
                    metrics[key] = value.item()
                elif isinstance(value, list):
                    metrics[key] = [
                        item.item() if isinstance(item, np.generic) else item
                        for item in value
                    ]
            logger.info("Metrics:\n%s", json.dumps(metrics, indent=4))
            with open(folder_path / "metric.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, allow_nan=False)

            inference_peak_allocated_memory = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                inference_peak_allocated_memory = torch.cuda.max_memory_allocated(self.device)
            self._update_run_metadata(
                checkpoint_location_itr,
                {
                    "run_status": "complete",
                    "inference_ms_per_sample": (
                        inference_elapsed_ms / inference_samples
                        if inference_samples and not recovered_from_cache
                        else None
                    ),
                    "inference_samples": inference_samples,
                    "inference_recovered_from_cache": recovered_from_cache,
                    "warmup_batches": warmup_batches,
                    "timing_protocol": timing_protocol,
                    "inference_peak_allocated_memory": inference_peak_allocated_memory,
                    "peak_allocated_memory_unit": "bytes",
                    **self._artifact_metrics(model_test),
                },
            )

            if self.configs.save_arrays:
                for tensor_name in input_tensor_names:
                    if array_dict[tensor_name] is not None:
                        np.save(folder_path / f"input_{tensor_name}.npy", array_dict[tensor_name])
                for tensor_name in output_tensor_names:
                    if array_dict[tensor_name] is not None:
                        np.save(folder_path / f"output_{tensor_name}.npy", array_dict[tensor_name])
