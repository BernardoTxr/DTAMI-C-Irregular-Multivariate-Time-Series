"""Fit fresh deterministic DTAMI-C models on the Shukla--Marlin synthetic task."""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models.DTAMI_C_Interpolation import Model

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (2024, 2025, 2026, 2027, 2028)


def build(width):
    return Model(SimpleNamespace(task_name="interpolation", enc_in=1, d_model=width,
                                 pred_len_max_irr=None, pred_len=1, dtami_c_beta=0.5))


def _event_states(model, values, times, active, *, reverse):
    """Reuse each ingested prefix/suffix across all the queries it borders."""
    hidden = values.new_zeros(len(values), model.hidden_size)
    last = torch.zeros_like(times[:, 0])
    seen = torch.zeros_like(active[:, 0])
    states = []
    order = range(times.shape[1] - 1, -1, -1) if reverse else range(times.shape[1])
    for step, i in enumerate(order):
        present = active[:, i]
        current = torch.where(present, times[:, i], last)
        translated = hidden
        if step:
            translated = model.time_translation(hidden, torch.where(seen, current - last, 0))
        features = torch.stack((values[:, i], present.to(values.dtype)), dim=1)
        update = model.ingestion(features, translated)
        hidden = torch.where(present[:, None], update, hidden)
        states.append(hidden)
        last, seen = current, seen | present
    return torch.stack(states[::-1] if reverse else states, dim=1)


def predict(model, values, times, mask):
    """All held-out grid points, including edges with context on only one side."""
    batch, length = mask.shape
    rows = torch.arange(length, device=values.device).expand_as(mask)
    counts = mask.sum(1)
    if counts.min().item() == 0:
        raise ValueError("A trajectory must contain observations")
    event = rows.masked_fill(~mask, length).sort(dim=1).values[:, :int(counts.max())]
    active = event < length
    safe = event.clamp_max(length - 1)
    et = times[safe]
    ev = values.gather(1, safe).masked_fill(~active, 0)
    forward = _event_states(model, ev, et, active, reverse=False)
    backward = _event_states(model, ev, et, active, reverse=True)
    order = mask.long().cumsum(1)
    # The state decoded at an observed point may include that measurement.
    # Such coordinates are displayed for visualization and are never scored.
    prev = order - 1
    nxt = order - mask.long()
    has_left = prev >= 0
    has_right = nxt < counts[:, None]
    bi = torch.arange(batch, device=values.device)[:, None]

    def advance(states, index, available):
        index = index.clamp(0, states.shape[1] - 1)
        dt = torch.where(available, times[None] - et[bi, index], 0)
        state = states[bi, index].reshape(-1, model.hidden_size)
        result = model.time_translation(state, dt.reshape(-1)).reshape(batch, length, -1)
        return torch.where(available[..., None], result, 0)

    lhs = advance(forward, prev, has_left)
    rhs = advance(backward, nxt, has_right)
    denom = has_left.to(values.dtype) + has_right.to(values.dtype)
    return model.output_projection((lhs + rhs) / denom[..., None]).squeeze(-1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def arr_hash(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def points(true, pred, mask):
    err = (pred - true).double()[mask]
    return {"count": len(err), "mse": err.square().mean().item(), "mae": err.abs().mean().item()}


@torch.inference_mode()
def evaluate(model, values, times, masks, batch_size):
    model.eval()
    preds = []
    for v, m in zip(values.split(batch_size), masks.split(batch_size), strict=True):
        preds.append(predict(model, v, times, m))
    pred = torch.cat(preds)
    hidden = ~masks
    left = masks.int().cumsum(1) > 0
    right = masks.int().flip((1,)).cumsum(1).flip((1,)) > 0
    bracketed = hidden & left & right
    stats = {"all": points(values, pred, hidden),
             "interior": points(values, pred, bracketed),
             "outside_span": points(values, pred, hidden & ~bracketed)}
    return stats, pred


def train_epoch(model, optimizer, values, times, masks, batch_size):
    model.train()
    for v, m in zip(values.split(batch_size), masks.split(batch_size), strict=True):
        optimizer.zero_grad(set_to_none=True)
        predictions = predict(model, v, times, m)
        residual = (predictions - v)[~m]
        loss = residual.square().mean() + model.parseval_loss()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        model.post_step()


def new_model(args, seed):
    torch.manual_seed(seed)
    model = build(args.width).to(args.device)
    return model, torch.optim.Adam(model.parameters(), lr=args.lr)


def select_epoch(cohort, args, folder, seed, val_mode):
    # Filter the official fitting pool so checkpoint choice never sees its own examples.
    train_ids = cohort.splits["train"]
    val_ids = cohort.splits["validation"]
    keep = ~torch.isin(train_ids, val_ids)
    if keep.sum() != 1280 or len(val_ids) != 320:
        raise ValueError("Unexpected validation partition")
    times = cohort.times.to(args.device)
    val = cohort.values[val_ids].to(args.device)
    val_masks = cohort.eval_masks("validation", mode=val_mode).to(args.device)
    train = cohort.values[train_ids[keep]].to(args.device)
    model, optimizer = new_model(args, seed)
    record = folder / "selection.json"
    if record.is_file():
        return json.loads(record.read_text())
    losses = []
    best = math.inf
    best_epoch = 0
    for epoch in range(1, args.max_epochs + 1):
        m = cohort.train_masks(epoch)[keep].to(args.device)
        train_epoch(model, optimizer, train, times, m, args.batch_size)
        result, _ = evaluate(model, val, times, val_masks, args.batch_size)
        val_mse = result["all"]["mse"]
        losses.append(val_mse)
        if val_mse < best:
            best, best_epoch = val_mse, epoch
        if epoch == 1 or epoch % 10 == 0:
            print(f"{folder.parent.name} {seed} validation epoch {epoch} mse {val_mse:.6f} best {best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    outcome = {"best_epoch": best_epoch, "validation_mse": best,
               "epochs": len(losses), "validation_history": losses,
               "validation_mask_sha256": arr_hash(val_masks)}
    write(record, outcome)
    return outcome


def train_one(cohort, protocol, args, folder, seed, signature):
    path = folder / "fit.json"
    if path.exists():
        fit = json.loads(path.read_text())
        if fit["signature"] != signature or fit["checkpoint_sha256"] != digest(folder / "best.pt"):
            raise ValueError(f"Incompatible fit in {folder}")
        return fit
    started = time.monotonic()
    mode = "sparse" if protocol == "paper" else "half"
    select = select_epoch(cohort, args, folder, seed, mode)
    model, optimizer = new_model(args, seed)
    times = cohort.times.to(args.device)
    train = cohort.values[cohort.splits["train"]].to(args.device)
    for epoch in range(1, select["best_epoch"] + 1):
        train_epoch(model, optimizer, train, times, cohort.train_masks(epoch).to(args.device), args.batch_size)
        if epoch % 25 == 0:
            print(f"{protocol} {seed} refit {epoch}/{select['best_epoch']}", flush=True)
    model.zero_grad(set_to_none=True)
    checkpoint = folder / "best.pt"
    save(checkpoint, model.state_dict())
    ids = cohort.splits["test"]
    test = cohort.values[ids].to(args.device)
    masks = cohort.eval_masks("test", mode=mode).to(args.device)
    stats, predictions = evaluate(model, test, times, masks, 5)
    np.savez_compressed(folder / "test.npz", ids=ids.numpy(), time=times.cpu().numpy(),
                        observed=masks.cpu().numpy(), noisy=test.cpu().numpy(),
                        clean=cohort.clean[ids].numpy(), pred=predictions.cpu().numpy())
    demo = {}
    for count in (3, 10, 20):
        selected = cohort.eval_masks("test", mode=count)[:20].to(args.device)
        with torch.inference_mode():
            demo[f"pred_{count}"] = predict(model, test[:20], times, selected).cpu().numpy()
        demo[f"observed_{count}"] = selected.cpu().numpy()
    np.savez_compressed(folder / "examples.npz", time=times.cpu().numpy(), ids=ids[:20].numpy(),
                        noisy=test[:20].cpu().numpy(), clean=cohort.clean[ids[:20]].numpy(), **demo)
    meta = {"seed": seed, "signature": signature, "model": "DTAMI-C", "protocol": protocol,
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "seconds": time.monotonic() - started, "selected_epoch": select["best_epoch"],
            "selection_epochs": select["epochs"], "validation_mse": select["validation_mse"],
            "test_mask_sha256": arr_hash(masks), "checkpoint_sha256": digest(checkpoint), "test": stats}
    write(path, meta)
    print(f"{protocol} {seed} complete: {stats['all']}", flush=True)
    return meta


def summarize(root, protocol, all_seeds):
    completed = []
    for seed in all_seeds:
        path = root / protocol / str(seed) / "fit.json"
        if path.is_file():
            completed.append(json.loads(path.read_text()))
    if not completed:
        return
    summary = {"protocol": protocol, "seeds": [f["seed"] for f in completed],
               "model": "DTAMI-C", "parameters": completed[0]["parameters"],
               "selected_epochs": [f["selected_epoch"] for f in completed], "test": {}}
    for coverage in ("all", "interior", "outside_span"):
        counts = {f["test"][coverage]["count"] for f in completed}
        if len(counts) != 1 or len({f["test_mask_sha256"] for f in completed}) != 1:
            raise ValueError("Mismatch in held-out evaluation support")
        report = {"count": counts.pop()}
        for name in ("mse", "mae"):
            values = np.array([f["test"][coverage][name] for f in completed])
            report[name] = {"mean": float(values.mean()),
                            "sd": float(values.std(ddof=1)) if len(values) > 1 else None}
        summary["test"][coverage] = report
    write(root / protocol / "summary.json", summary)


def main():
    import fcntl
    from . import data
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--protocols", nargs="+", choices=("paper","upstream"), default=("paper","upstream"))
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    cli.add_argument("--output", type=Path, default=ROOT / "storage/shukla_synthetic/full")
    cli.add_argument("--width", type=int, default=64)
    cli.add_argument("--batch-size", type=int, default=128)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--patience", type=int, default=10)
    cli.add_argument("--max-epochs", type=int, default=2000)
    args = cli.parse_args()
    args.output = args.output.resolve()
    if args.output == ROOT / "storage/shukla_synthetic/full" and (
        (args.width, args.batch_size, args.lr, args.patience, args.max_epochs) != (64,128,1e-4,10,2000)
        or not set(args.seeds).issubset(SEEDS)
    ):
        raise ValueError("Use a separate output directory for pilot configurations")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for protocol in args.protocols:
        cohort = data.load_cohort(protocol)
        d = args.output / protocol
        d.mkdir(exist_ok=True)
        sources = [Path(__file__), Path(data.__file__), ROOT / "models/DTAMI_C.py",
                   ROOT / "models/DTAMI_C_Interpolation.py"]
        doc = {"generator": cohort.provenance, "fit_seeds": list(SEEDS),
               "model": "DTAMI-C width %d, beta 0.5; default spectral initialization" % args.width,
               "input": "Left/right prefix/suffix GRU states at surrounding visible observations. Signed time transports are averaged in latent space before one decoder. A query outside the observed span uses the sole available transported state.",
               "training": "For each initialization, select the epoch with the lowest pointwise pooled validation MSE in a disjoint 1280/320 split, then reset the same seed and refit on all 1600 for that many epochs. Training masks are drawn on the official 1600 pool, then restricted for selection. Fixed upstream row order in batches.",
               "loss": "MSE on missing noisy observations plus the native DTAMI-C Parseval regularizer.",
               "metrics": "Pooled squared/absolute error on missing noisy observations. The clean curve is used for visualization only.",
               "optimizer": "Adam", "lr": args.lr, "batch_size": args.batch_size,
               "patience": args.patience, "max_epochs": args.max_epochs, "eval_mode": "sparse" if protocol == "paper" else "half",
               "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
               "runtime": {"device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                           "torch": str(torch.__version__), "numpy": str(np.__version__),
                           "host": platform.node(), "precision": "float32"}}
        signature = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        with (d / ".manifest.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = d / "protocol.json"
            if manifest.exists() and json.loads(manifest.read_text()) != doc:
                raise ValueError(f"Incompatible protocol in {d}")
            write(manifest, doc)
        for seed in args.seeds:
            folder = d / str(seed)
            folder.mkdir(exist_ok=True)
            with (folder / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                train_one(cohort, protocol, args, folder, seed, signature)
            with (d / ".manifest.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                summarize(args.output, protocol, SEEDS)
    print("Completed requested fits.", flush=True)


if __name__ == "__main__":
    main()
