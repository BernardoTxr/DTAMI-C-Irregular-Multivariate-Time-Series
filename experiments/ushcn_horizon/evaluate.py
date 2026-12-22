"""Replay the published USHCN checkpoints on increasingly long, fixed-context forecasts."""

import argparse
import copy
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.setdefault("PYOMNITS_LOG_DIR", str(Path(tempfile.gettempdir()) / "ushcn-horizon-pyomnits"))
from horizon_data import HORIZONS, horizon_loader

PANEL = ("DTAMI_C", "APN", "tPatchGNN", "GRU_D", "LastObservation")
REFERENCE = "Warpformer"
FORECASTING = ROOT / "asoc/current_ushcn_results/forecasting.json"
RUNS = ROOT / "asoc/results/runs.csv"
STORAGE = ROOT / "storage/results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, contents):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def checkpoint_run(name, entry, rows, guarded_hash):
    row, = [r for r in rows if r["dataset"] == "USHCN" and r["model"] == name
            and r["seed"] == str(entry["seed"]) and r["config_sha256"] == entry["config_sha256"]
            and r["launch_record_id"] == entry["launch_record_id"]]
    config_path = STORAGE / row["config_path"]
    run_dir = config_path.parent
    if sha(config_path) != entry["config_sha256"]:
        raise ValueError(f"{name}: config digest mismatch")
    for kind in ("metric", "checkpoint"):
        if not entry[kind + "_sha256"] and name == "LastObservation" and kind == "checkpoint":
            continue
        file = STORAGE / row[kind + "_path"]
        payload = file.relative_to(run_dir).as_posix().encode() + b"\0" + file.read_bytes() + b"\0"
        if row[kind + "_sha256"] != entry[kind + "_sha256"] or hashlib.sha256(payload).hexdigest() != entry[kind + "_sha256"]:
            raise ValueError(f"{name}: {kind} bundle digest mismatch")
    tree = row["source_tree_sha256"]
    if tree != entry["source_tree_sha256"]:
        raise ValueError(f"{name}: wrong source tree")
    snapshot, = (ROOT / "storage/source_snapshots").glob(f"*{tree[:8]}*.tar.gz")
    model_path = f"models/{name}.py"
    native_hash = sha(ROOT / model_path)
    with tarfile.open(snapshot) as archive:
        if native_hash != hashlib.sha256(archive.extractfile(model_path).read()).hexdigest():
            raise ValueError(f"{name}: local model does not match historical snapshot")
    conf = SimpleNamespace(**yaml.safe_load(config_path.read_text()))
    if name == "DTAMI_C" and (native_hash != guarded_hash or conf.dtami_c_beta != .5
                               or row["run_kind"] != "final_reliability_beta_0p5"):
        raise ValueError("Selected DTAMI-C must be the current guarded beta=.5 model")
    return row, conf, native_hash


def pool(prediction, truth, mask):
    residual = (prediction.astype("float64") - truth)[mask.astype(bool)]
    if not residual.size or not np.isfinite(residual).all():
        raise ValueError("Empty observations or nonfinite observed prediction")
    return {"mse": float(np.mean(residual**2)), "mae": float(np.mean(np.abs(residual))),
            "n_observed": int(residual.size)}


def describe(records):
    def group(group_name):
        result = {}
        for h in records[0][group_name]:
            rows = [r[group_name][h] for r in records]
            counts = {r["n_observed"] for r in rows}
            assert len(counts) == 1
            g = {"n_observed": counts.pop()}
            for metric in ("mse", "mae"):
                values = [r[metric] for r in rows]
                g[metric + "_mean"] = float(np.mean(values))
                g[metric + "_sd"] = float(np.std(values, ddof=1)) if len(rows) > 1 else None
            result[h] = g
        return result
    summary = {"seeds": [r["seed"] for r in records], "cumulative": group("cumulative"), "disjoint": group("disjoint")}
    for metric in ("mse", "mae"):
        ranks = [[point[metric] for point in r["rank"]] for r in records]
        summary[f"rank_{metric}_mean"] = np.mean(ranks, axis=0).tolist()
        summary[f"rank_{metric}_sd"] = np.std(ranks, axis=0, ddof=1).tolist() if len(records) > 1 else None
    summary["max_original_mse_difference"] = max(abs(r["replay_difference"]["mse"]) for r in records)
    return summary


def make_cohort(batches):
    return {k: torch.cat([b[k] for b in batches]).cpu().numpy()
            for k in ("station_id", "sample_ID", "y", "y_mask", "y_mark")}


def load_model(name, row, cfg, horizon, device):
    cfg = copy.copy(cfg)
    # Native GRU-D iterates this integer bound; its recurrent weights are independent of length.
    if name == "GRU_D":
        cfg.pred_len_max_irr = horizon
    m = importlib.import_module("models." + name).Model(cfg).to(device)
    if name != "LastObservation":
        state = torch.load(STORAGE / row["checkpoint_path"], map_location=device, weights_only=True)
        m.load_state_dict(state, strict=True)
    return m.eval()


def predict(model, inputs, q, dummy_value=0., dummy_mask=0.):
    y_mark = inputs["y_mark"][:, :q]
    dummy = inputs["x"].new_full((len(y_mark), q, inputs["x"].shape[-1]), dummy_value)
    return model(x=inputs["x"], x_mask=inputs["x_mask"], x_mark=inputs["x_mark"],
                 y_mark=y_mark, y=dummy, y_mask=torch.full_like(dummy, dummy_mask), exp_stage="test")["pred"]


@torch.inference_mode()
def replay_patch_native(model, batches, cohort, canonical_prediction, device):
    # Re-run the archived three-target collator, including its 33-slot future patch.
    # Its physical boundary omits two observed scalars from station 298.
    all_p, all_y, all_mask = [], [], []
    selected = np.zeros_like(cohort["y_mask"][:, :3], dtype=bool)
    cursor = 0
    for b in batches:
        inp = {k:b[k].to(device) for k in ("x", "x_mask", "x_mark", "y_mark")}
        pred = predict(model, inp, b["y"].shape[1]).cpu().numpy()
        observed = b["y_mask"].numpy().astype(bool)
        t = b["y_mark"][:, :, 0].numpy()
        truth = b["y"].numpy()
        for row, slot in zip(*observed.any(-1).nonzero()):
            actual = cursor + row
            rank, = np.flatnonzero(cohort["y_mark"][actual,:3,0] == t[row,slot])
            variables = observed[row,slot]
            np.testing.assert_array_equal(truth[row,slot,variables], cohort["y"][actual,rank,variables])
            np.testing.assert_allclose(pred[row,slot,variables], canonical_prediction[actual,rank,variables],
                                       atol=2e-5, rtol=2e-5)
            selected[actual,rank,variables] = True
        cursor += len(pred)
        all_p.append(pred)
        all_y.append(truth)
        all_mask.append(observed)
    result = pool(np.concatenate(all_p), np.concatenate(all_y), np.concatenate(all_mask))
    if result["n_observed"] != 367 or int(selected.sum()) != 367:
        raise ValueError("Unexpected archival t-PatchGNN support")
    return result, selected


@torch.inference_mode()
def run_one(name, entry, row, cfg, source, batches, cohort, output, device, native_batches=None):
    pred = {}
    archived = json.loads((STORAGE / row["metric_path"]).read_text())
    cumulative, disjoint, replay, differences = {}, {}, {}, {}
    native_mask = cohort["y_mask"][:, :3].astype(bool)
    horizons = (3,) if name == REFERENCE else HORIZONS
    for h in horizons:
        m = load_model(name, row, cfg, h, device)
        seq = []
        for b in batches:
            inp = {k:b[k].to(device) for k in ("x", "x_mask", "x_mark", "y_mark")}
            values = predict(m, inp, h)
            if values.shape != (len(b["x"]), h, cfg.enc_in):
                raise ValueError(f"{name}: wrong native forecast shape")
            if not seq:
                torch.testing.assert_close(values, predict(m, inp, h, 77., 1.), rtol=0, atol=0)
            seq.append(values.cpu().numpy())
        pred[h] = np.concatenate(seq)
        if not np.isfinite(pred[h]).all():
            raise ValueError(f"{name}, H={h}: nonfinite forecast")
        start = 0 if h == 3 else horizons[horizons.index(h) - 1]
        cumulative[h] = pool(pred[h], cohort["y"][:,:h], cohort["y_mask"][:,:h])
        disjoint[h] = pool(pred[h][:,start:], cohort["y"][:,start:h], cohort["y_mask"][:,start:h])
        if h == 3:
            native_result = cumulative[h]
            if name == "tPatchGNN":
                native_result, native_mask = replay_patch_native(m, native_batches, cohort, pred[h], device)
            for field in ("mse", "mae"):
                replay[field] = native_result[field] - archived[field.upper()]
                if abs(replay[field]) > 1.e-5:
                    raise ValueError(f"{name} {entry['seed']} H=3 {field} replay differs by {replay[field]}")
        else:
            for shorter in horizons[:horizons.index(h)]:
                delta = float(np.max(np.abs(pred[h][:,:shorter] - pred[shorter])))
                differences[f"{shorter}_vs_{h}"] = delta
                np.testing.assert_allclose(pred[h][:,:shorter], pred[shorter], rtol=2e-5, atol=2e-5)
    longest = horizons[-1]
    rank = [pool(pred[longest][:,i], cohort["y"][:,i], cohort["y_mask"][:,i]) for i in range(longest)]
    folder = output / name
    folder.mkdir(exist_ok=True)
    archive = folder / f"seed_{entry['seed']}_predictions.npz"
    np.savez_compressed(archive, native_H3_mask=native_mask, **{f"prediction_{h}": a for h,a in pred.items()})
    record = dict(model=name, seed=entry["seed"], archival_run=entry,
                  native_model_sha256=source, source_tree_sha256=row["source_tree_sha256"],
                  raw_checkpoint_sha256=sha(STORAGE / row["checkpoint_path"]) if row["checkpoint_path"] else None,
                  checkpoint_path=row["checkpoint_path"], config_path=row["config_path"], metric_path=row["metric_path"],
                  original_H3=archived, native_H3=native_result, replay_difference=replay,
                  common_minus_native_H3={k:cumulative[3][k]-native_result[k] for k in ("mse","mae","n_observed")}, prefix_max_abs_differences=differences,
                  placeholder_value_and_mask_invariant=True, cumulative=cumulative, disjoint=disjoint, rank=rank,
                  predictions_sha256=sha(archive))
    write_json(folder / f"seed_{entry['seed']}.json", record)
    return record


def evaluate(output, device):
    summary = json.loads(FORECASTING.read_text())
    with RUNS.open() as f:
        rows = list(csv.DictReader(f))
    output.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    canonical = None
    main, reference = {}, {}
    for name in (*PANEL, REFERENCE):
        model_entry, = [g for g in summary["models"] if g["model"] == name]
        collected = []
        for entry in model_entry["runs"]:
            row, cfg, source = checkpoint_run(name, entry, rows, summary["dtami_c_model_sha256"])
            key = (cfg.collate_fn, cfg.seq_len_max_irr, cfg.patch_len_max_irr, cfg.patch_len, cfg.batch_size)
            if key not in cohorts:
                ds, loader = horizon_loader(cfg, horizon=24)
                samples = list(loader)
                native_batches = None
                if cfg.collate_fn == "collate_fn_patch":
                    native_batches = list(torch.utils.data.DataLoader(ds.native, batch_size=cfg.batch_size,
                                          shuffle=False, num_workers=0, collate_fn=ds._native_collate))
                cohorts[key] = (samples, make_cohort(samples), native_batches)
                if canonical is None:
                    canonical = cohorts[key][1]
                    np.savez_compressed(output / "cohort.npz", **canonical)
                else:
                    for k,v in canonical.items():
                        np.testing.assert_array_equal(cohorts[key][1][k],v)
            samples, cohort, native_batches = cohorts[key]
            record = run_one(name, entry, row, cfg, source, samples, cohort, output, device, native_batches)
            collected.append(record)
            print(name, entry["seed"], [round(g["mse"],6) for g in record["cumulative"].values()], flush=True)
        (reference if name == REFERENCE else main)[name] = describe(collected)
    write_json(output / "summary.json", dict(horizons=list(HORIZONS), models=main, reference_only=reference,
               cohort_sha256=sha(output / "cohort.npz"), stations=len(canonical["station_id"]),
               sources={str(p.relative_to(ROOT)): sha(p) for p in (FORECASTING, RUNS, Path(__file__), HERE/"horizon_data.py")},
               device=str(device), torch_version=str(torch.__version__), metric="MSE and MAE pooled over observed scalar values"))
    print("Completed and verified",len(main),"extended methods plus the short-horizon reference",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluate(args.output, torch.device(args.device))
