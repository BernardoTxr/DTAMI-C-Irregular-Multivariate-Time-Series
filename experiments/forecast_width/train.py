"""Run the forecasting width study with the archived PyOmniTS source and launch arguments."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STORAGE = ROOT / "storage/forecast_width"
SOURCE = STORAGE / "source"
ARCHIVE = ROOT / "storage/source_snapshots/post_beta_stability_fix_4837de93f47f.tar.gz"
ARCHIVE_HASH = "d02c75bd94ee8c7e285eaed81370bffdab3004beb9332dd7f3cb423d29ab5cd8"
LAUNCH = {
    "USHCN": ROOT / "storage/asoc_launch_records/20261029T092919832612Z_final_reliability_beta_0p5.json",
    "HumanActivity": ROOT / "storage/human_activity_forecasting/source/storage/asoc_launch_records/20261220T185419409550Z_final_human_activity_current.json",
}
SUMMARY = {
    "USHCN": ROOT / "experiments/ushcn_efficiency/summary.json",
    "HumanActivity": ROOT / "experiments/human_activity_forecasting/summary.json",
}
SEEDS = range(2024, 2029)
WIDTHS = (16, 32, 64, 128)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def setup():
    if digest(ARCHIVE) != ARCHIVE_HASH:
        raise ValueError("The archived forecasting source differs from the published release.")
    SOURCE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                raise ValueError(f"Unexpected member {member.name}")
            path = SOURCE / member.name
            if path.exists():
                if path.read_bytes() != archive.extractfile(member).read():
                    raise ValueError(f"Frozen source differs at {member.name}")
            else:
                archive.extract(member, SOURCE, filter="data")
    datasets = SOURCE / "storage/datasets"
    datasets.parent.mkdir(exist_ok=True)
    if not datasets.exists():
        datasets.symlink_to(ROOT / "storage/datasets", target_is_directory=True)
    if datasets.resolve() != (ROOT / "storage/datasets").resolve():
        raise ValueError("Unexpected dataset directory")
    sys.path.insert(0, str(ROOT))
    from asoc.dataset_manifest import validate_dataset_manifest
    campaign = json.loads((SOURCE / "asoc/real_data_campaign.json").read_text())
    for dataset, launch in LAUNCH.items():
        record = json.loads(launch.read_text())
        observed = validate_dataset_manifest(ROOT / f"storage/asoc_dataset_manifests/{dataset}.json", campaign, dataset)
        if observed != record["dataset_provenance"][dataset]:
            raise ValueError(f"The {dataset} data or split differs from the reference study.")


def run_fit(dataset, width, cell):
    seed = cell["seed"]
    path = STORAGE / "fits" / dataset / str(width) / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "completed.json"
    if marker.is_file():
        return
    args = list(cell["command"])
    args[0] = sys.executable
    args[args.index("--d_model") + 1] = str(width)
    launch = path / "launch.json"
    previous = sorted(path.glob("launch.attempt*.json"))
    if launch.exists():
        attempt = len(previous) + 1
        launch.replace(path / f"launch.attempt{attempt}.json")
        gpu = path / "gpu.jsonl"
        if gpu.exists():
            gpu.replace(path / f"gpu.attempt{attempt}.jsonl")
        previous.append(launch)
    model_id = f"DTAMI_C_width{width}_seed{seed}"
    if previous:
        model_id += f"_retry{len(previous)}"
    args[args.index("--model_id") + 1] = model_id
    results_root = SOURCE / "storage/results" / dataset / dataset / "DTAMI_C" / model_id
    before = set(results_root.glob("*/*/iter0"))
    write_json(path / "launch.json", {
        "dataset": dataset, "seed": seed, "width": width, "command": args,
        "reference_launch": str(LAUNCH[dataset].relative_to(ROOT)),
        "reference_launch_sha256": digest(LAUNCH[dataset]),
        "source_archive_sha256": ARCHIVE_HASH, "dataset_provenance": cell["dataset_provenance"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"Starting {dataset} H={width}, seed={seed}", flush=True)
    with (path / "train.log").open("a") as log:
        subprocess.run(args, cwd=SOURCE, env={**os.environ, **cell["environment"]},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    run_dir, = set(results_root.glob("*/*/iter0")) - before
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    if meta["run_status"] != "complete" or not meta["checkpoint_reload"]["succeeded"]:
        raise ValueError(f"Run lacks a successful checkpoint test: {run_dir}")
    write_json(marker, {"run_dir": str(run_dir.relative_to(ROOT)), "completed_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Completed {dataset} H={width}, seed={seed}", flush=True)


def wait_briefly_for_gpu():
    from monitor import gpu_snapshot
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if not gpu_snapshot()[0]:
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-table", type=Path, help="Optional manuscript copy of the updated table")
    args = parser.parse_args()
    STORAGE.mkdir(parents=True, exist_ok=True)
    with (STORAGE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup()
        with (STORAGE / "monitor.log").open("a") as log:
            subprocess.Popen([sys.executable, "-u", str(HERE / "monitor.py")],
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        report = [sys.executable, str(HERE / "report.py")]
        if args.manuscript_table:
            report.extend(["--manuscript-table", str(args.manuscript_table.resolve())])
        for width in (16, 32, 128):
            for dataset in ("HumanActivity", "USHCN"):
                cells = json.loads(LAUNCH[dataset].read_text())["cells"]
                if [c["seed"] for c in cells] != list(SEEDS):
                    raise ValueError(f"Unexpected seed grid for {dataset}")
                for cell in cells:
                    folder = STORAGE / "fits" / dataset / str(width) / str(cell["seed"])
                    exhausted = folder / "retries_exhausted.json"
                    if exhausted.exists():
                        print(f"Skipping exhausted run: {folder}", flush=True)
                        continue
                    if not (folder / "completed.json").exists():
                        for attempt in range(1, 4):
                            wait_briefly_for_gpu()
                            try:
                                run_fit(dataset, width, cell)
                                break
                            except subprocess.CalledProcessError as error:
                                failure = {"attempt": attempt, "exit_code": error.returncode,
                                           "time_utc": datetime.now(timezone.utc).isoformat()}
                                write_json(folder / f"failure{attempt}.json", failure)
                                print(f"Native training exited {error.returncode}: {folder}", flush=True)
                                if attempt == 3:
                                    write_json(exhausted, failure)
                                else:
                                    time.sleep(30)
                    subprocess.run(report, cwd=ROOT, check=True)
        subprocess.run(report + ["--require-complete"], cwd=ROOT, check=True)
        print("Verified complete width study", flush=True)


if __name__ == "__main__":
    main()
