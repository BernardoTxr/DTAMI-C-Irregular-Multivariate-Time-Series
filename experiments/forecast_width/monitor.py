"""Sample co-running CUDA processes during the native width study."""
import fcntl
import json
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

from train import STORAGE

INTERVAL = 15


def gpu_snapshot():
    """Identify compute processes by PID and record device-wide SM utilization."""
    procs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=8)
    util = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=8)
    return [int(p) for p in procs.splitlines() if p.strip()], int(util.strip())


def sample(active):
    pids, util = gpu_snapshot()
    for launch_file in active:
        launch = json.loads(launch_file.read_text())
        model_id = launch["command"][launch["command"].index("--model_id") + 1]
        own = []
        for pid in pids:
            try:
                args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except (FileNotFoundError, PermissionError):
                continue
            if model_id.encode() in args:
                own.append(pid)
        record = {"time_utc": datetime.now(timezone.utc).isoformat(),
                  "own": own, "other": sorted(set(pids) - set(own)), "gpu_utilization_pct": util}
        with (launch_file.parent / "gpu.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")


def main():
    STORAGE.mkdir(parents=True, exist_ok=True)
    with (STORAGE / "monitor.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            launches = list((STORAGE / "fits").glob("*/*/*/launch.json"))
            active = [p for p in launches if not (p.parent / "completed.json").exists()]
            if len(launches) == 30 and not active:
                return
            if active:
                try:
                    sample(active)
                except (ValueError, OSError, subprocess.SubprocessError) as e:
                    print(f"GPU polling error: {e}", flush=True)
            time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
