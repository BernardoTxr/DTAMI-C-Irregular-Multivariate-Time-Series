"""Fit tied forward/reversed DTAMI-C with one relative-validation plateau reduction."""
import copy
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "two_sided"))
from fit import Model, Loss, estimate


def fit_model(seed, train_batch, validation_batch, cfg, batch_size=48, learning_rate=0.003, predict=estimate):
    """Return the raw minimum-validation checkpoint and a complete stopping-rule trace.

    The caller supplies extracted, disjoint training/validation data and config.
    All input tensors must be on CPU. Test data and simulator parameters are absent.
    """
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = Model(cfg).cpu()
    criterion = Loss(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffler = torch.Generator().manual_seed(seed + 50000)
    best = math.inf
    meaningful = math.inf
    best_epoch, reduced_epoch, saved = 0, None, None
    wait, epoch, updates = 0, 0, 0
    values, rates, anchors, waits, events = [], [], [], [], []
    wall, cpu = time.perf_counter(), time.process_time()
    while True:
        epoch += 1
        model.train()
        order = torch.randperm(train_batch["left"].shape[0], generator=shuffler)
        rates.append(float(optimizer.param_groups[0]["lr"]))
        for indices in order.split(batch_size):
            batch = {k: v[indices] for k, v in train_batch.items()}
            optimizer.zero_grad(set_to_none=True)
            prediction, _, _, _, penalty = predict(model, batch, training=True)
            loss = criterion(pred=prediction, true=batch["y"], regularization=penalty)["loss"]
            if not torch.isfinite(loss):
                raise ArithmeticError(f"nonfinite train loss for seed {seed}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.post_step()
            updates += 1
        model.eval()
        with torch.no_grad():
            pred = predict(model, validation_batch)[0]
            value = float(criterion(pred=pred, true=validation_batch["y"])["loss"])
        if not math.isfinite(value):
            raise ArithmeticError(f"nonfinite validation loss for seed {seed}, epoch {epoch}")
        values.append(value)
        if value < best:
            best, best_epoch, saved = value, epoch, copy.deepcopy(model.state_dict())
        event = "wait"
        if value <= 0.99 * meaningful:
            meaningful, wait, event = value, 0, "meaningful_improvement"
        else:
            wait += 1
        if wait == 8:
            if reduced_epoch is None:
                reduced_epoch = epoch
                optimizer.param_groups[0]["lr"] *= 0.5
                wait, event = 0, "reduce"
            else:
                event = "stop"
        anchors.append(meaningful)
        waits.append(wait)
        events.append(event)
        if event == "stop":
            break
    model.load_state_dict(saved, strict=True)
    model.eval()
    return model, {"selected_epoch": best_epoch, "stopped_epoch": epoch,
                   "reduction_epoch": reduced_epoch, "validation_trace": values,
                   "epoch_learning_rate": rates, "meaningful_anchor": anchors,
                   "wait_after_check": waits, "event": events, "optimizer_updates": updates,
                   "training_cpu_seconds": time.process_time() - cpu,
                   "training_wall_seconds": time.perf_counter() - wall,
                   "status": "stopped_on_second_plateau"}
