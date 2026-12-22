"""Verify native forecasting artifacts and typeset the latent-width study."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

import torch
import yaml

from train import ARCHIVE_HASH, HERE, LAUNCH, ROOT, SEEDS, STORAGE, SUMMARY, WIDTHS, digest

METRICS = ("MSE", "MAE", "training_peak_allocated_memory", "inference_peak_allocated_memory",
           "training_ms_per_iteration", "inference_ms_per_sample")
FEATURES = {"USHCN": 5, "HumanActivity": 12}


def parameter_count(width, channels):
    return 4 * width ** 2 + 7 * width * channels + 7 * width + channels


def original_runs(dataset):
    summary = json.loads(SUMMARY[dataset].read_text())
    row, = [g for g in summary["models"] if g["model"] == "DTAMI_C"]
    return {entry["seed"]: entry for entry in row["runs"]}


def original_root(dataset):
    if dataset == "USHCN":
        return ROOT / "storage/results"
    return ROOT / "storage/human_activity_forecasting/source/storage/results"


def verify(dataset, width, reference):
    seed = reference["seed"]
    ref_root = original_root(dataset)
    if width == 64:
        folder = (ref_root / reference["config_path"]).parent
        occupied, samples = [], None
        if digest(folder / "run_metadata.json") != reference["metadata_sha256"]:
            raise ValueError(f"Original metadata changed: {folder}")
    else:
        fit = STORAGE / "fits" / dataset / str(width) / str(seed)
        if not (fit / "completed.json").exists():
            return None
        marker = json.loads((fit / "completed.json").read_text())
        folder = ROOT / marker["run_dir"]
        gpu_log = fit / "gpu.jsonl"
        checks = [json.loads(row) for row in gpu_log.read_text().splitlines()] if gpu_log.exists() else []
        samples = sum(bool(check["own"]) for check in checks)
        occupied = sorted({pid for check in checks if check["own"] for pid in check["other"]})
        launch = json.loads((fit / "launch.json").read_text())
        if launch["source_archive_sha256"] != ARCHIVE_HASH or launch["reference_launch_sha256"] != digest(LAUNCH[dataset]):
            raise ValueError(f"Width-run provenance mismatch: {folder}")
    cfg = yaml.safe_load((folder / "configs.yaml").read_text())
    published_cfg = yaml.safe_load((ref_root / reference["config_path"]).read_text())
    expected = dict(published_cfg, d_model=width)
    for name in ("model_id", "subfolder_train"):
        del expected[name], cfg[name]
    if cfg != expected or cfg["d_model"] != width or cfg["seed"] != seed:
        raise ValueError(f"Width-run configuration mismatch at {folder}: {[k for k in cfg if cfg[k] != expected.get(k)]}")
    meta = json.loads((folder / "run_metadata.json").read_text())
    published_meta = json.loads((ref_root / reference["metadata_path"]).read_text())
    keys = ("checkpoint_reload", "warmup_batches", "timing_protocol", "inference_samples",
            "peak_allocated_memory_unit", "validation_observation_definition", "validation_split",
            "best_validation_sample_count", "best_validation_observation_count")
    if any(meta[k] != published_meta[k] for k in keys):
        raise ValueError(f"Unexpected testing or selection protocol for {folder}")
    if meta["run_status"] != "complete" or meta["inference_recovered_from_cache"] or meta["best_validation_epoch"] < 1:
        raise ValueError(f"Incomplete or cached run for {folder}")
    for key in ("accelerator", "execution_device_type", "accelerator_compute_capability", "accelerator_count"):
        if meta["hardware"][key] != published_meta["hardware"][key]:
            raise ValueError(f"Device mismatch: {key}")
    for key in ("cuda", "pytorch", "cudnn", "nvidia_driver", "dependency_lock_sha256"):
        if meta["software"][key] != published_meta["software"][key]:
            raise ValueError(f"Software mismatch: {key}")
    checkpoint = folder / "pytorch_model.bin"
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if parameter_count(width, FEATURES[dataset]) != meta["trainable_parameters"]:
        raise ValueError(f"Parameter count mismatch for {folder}")
    if sum(t.numel() for t in weights.values()) != meta["trainable_parameters"]:
        raise ValueError(f"Checkpoint disagrees with parameter inventory for {folder}")
    metric, = folder.glob("eval_*/metric.json")
    scores = json.loads(metric.read_text())
    measures = {key: scores[key] for key in METRICS[:2]}
    for key in METRICS[2:]:
        measures[key] = meta[key] / 2**20 if "memory" in key else meta[key]
    if not all(math.isfinite(v) and v > 0 for v in measures.values()):
        raise ValueError(f"Invalid measurement for {folder}")
    if width == 64 and measures != reference["measurements"]:
        raise ValueError(f"H=64 measurements differ from the main forecasting study: {folder}")
    return {"seed": seed, "measurements": measures, "parameters": meta["trainable_parameters"],
            "best_epoch": meta["best_validation_epoch"], "stopping_epoch": meta["stopping_epoch"],
            "run_dir": str(folder.relative_to(ROOT)), "checkpoint_sha256": digest(checkpoint),
            "metric_sha256": digest(metric), "metadata_sha256": digest(folder / "run_metadata.json"),
            "other_gpu_processes": occupied, "active_gpu_samples": samples}


def collect():
    groups = []
    for dataset, channels in FEATURES.items():
        refs = original_runs(dataset)
        for width in WIDTHS:
            runs = [run for seed in SEEDS if (run := verify(dataset, width, refs[seed])) is not None]
            estimate = {}
            if len(runs) == len(SEEDS):
                for key in METRICS:
                    values = [r["measurements"][key] for r in runs]
                    estimate[key] = {"mean": mean(values), "sample_sd": stdev(values)}
            groups.append({"dataset": dataset, "width": width, "parameters": parameter_count(width, channels),
                           "runs": runs, "estimates": estimate})
    return groups


def table(groups):
    complete = all(len(g["runs"]) == len(SEEDS) for g in groups)
    shared = lambda g: any(r["other_gpu_processes"] for r in g["runs"])
    flagged = any(shared(g) and g["estimates"] for g in groups)
    lines = [r"\begin{table}[pos=!htbp]", r"\centering", r"\small",
             r"\caption{Forecasting performance as a function of latent width \(H\). Parameter counts follow Eq.~\eqref{eq:parameter-count}. MSE is the mean \(\pm\) sample standard deviation over five fits. Resource columns give five-fit means on the RTX 2080 SUPER, with batch sizes 16 (USHCN) and 32 (Human Activity). The \(H=64\) rows use the fits reported in the main text."
             + " Bold and underlined values give the lowest and second-lowest parameter counts, errors and memory peaks within each complete comparison."
             + (" Dashes denote measurements awaiting all five fits." if not complete else "")
             + (r" A dagger marks training times for a group in which another CUDA process was present during at least one fit." if flagged else "")
             + "}",
             r"\label{tab:appendix-width}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{Peak memory (MiB)} & Train time \\",
             r"\cmidrule(lr){5-6}",
             r"Dataset & \(H\) & Parameters & MSE & Train & Inference & (ms/iter.) \\",
             r"\midrule"]
    for dataset in FEATURES:
        block = [g for g in groups if g["dataset"] == dataset]
        if dataset != "USHCN":
            lines.append(r"\midrule")
        ranks = {}
        for key in ("parameters", "MSE", *METRICS[2:5]):
            if key == "parameters":
                values = [g[key] for g in block]
            else:
                values = [g["estimates"][key]["mean"] for g in block if key in g["estimates"]]
            ranks[key] = sorted(set(values))[:2] if len(values) == len(block) else []
        # No exclusivity log exists for the historical H=64 fits. Timings
        # describe each native run; they are not ranked across GPU workloads.
        ranks["training_ms_per_iteration"] = []
        def mark(val, key, label):
            rank = ranks[key]
            if val in rank:
                return (r"\textbf{" if val == rank[0] else r"\underline{") + label + "}"
            return label
        for i, g in enumerate(block):
            h, n, estimates = g["width"], g["parameters"], g["estimates"]
            label = ("Human Activity" if dataset == "HumanActivity" else dataset) if i == 0 else ""
            row = [label, str(h), mark(n, "parameters", f"{n:,}")]
            for key in ("MSE", *METRICS[2:5]):
                if key not in estimates:
                    row.append("---")
                    continue
                m, s = estimates[key]["mean"], estimates[key]["sample_sd"]
                text = mark(m, key, f"{m:.4f}" if key == "MSE" else f"{m:.2f}")
                if key == "MSE":
                    text += rf" \(\pm\) {s:.4f}"
                if key == "training_ms_per_iteration" and shared(g):
                    text += r"\(^{\dagger}\)"
                row.append(text)
            lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    if complete:
        for dataset, name in (("USHCN", "USHCN"), ("HumanActivity", "Human Activity")):
            block = [g for g in groups if g["dataset"] == dataset]
            best = min(g["estimates"]["MSE"]["mean"] for g in block)
            winners = [str(g["width"]) for g in block if g["estimates"]["MSE"]["mean"] == best]
            if len(winners) == 1:
                result = rf"at \(H={winners[0]}\)"
            else:
                result = r"for widths \(" + ", ".join(winners) + r"\)"
            lines.append(f"On {name}, the lowest mean test MSE across widths was {best:.4f} {result}.")
        lines.append("")
    return "\n".join(lines)


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
    tmp = Path(f.name)
    tmp.chmod(0o644)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-table", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    groups = collect()
    if args.require_complete and any(len(g["estimates"]) != len(METRICS) for g in groups):
        raise RuntimeError("The study is awaiting complete five-seed groups.")
    complete = all(len(g["runs"]) == len(SEEDS) for g in groups)
    result = {"complete": complete, "training_time_unit": "ms per iteration",
              "peak_memory_unit": "MiB; peak allocated by the PyTorch process",
              "source_archive_sha256": ARCHIVE_HASH, "seeds": list(SEEDS), "groups": groups}
    output = table(groups)
    atomic_text(HERE / "table.tex", output)
    if args.manuscript_table:
        atomic_text(args.manuscript_table, output)
    atomic_text(HERE / "results.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Verified", sum(len(g["runs"]) for g in groups), "of 40 fits")


if __name__ == "__main__":
    main()
