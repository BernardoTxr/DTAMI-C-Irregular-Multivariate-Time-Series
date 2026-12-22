"""Restart the width coordinator after an unexpected exit, with bounded retries."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

from train import HERE, ROOT, STORAGE, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-table", type=Path)
    args = parser.parse_args()
    command = [sys.executable, "-u", str(HERE / "train.py")]
    if args.manuscript_table:
        command.extend(["--manuscript-table", str(args.manuscript_table.resolve())])
    state_path = STORAGE / "supervisor.json"
    STORAGE.mkdir(parents=True, exist_ok=True)
    with (STORAGE / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(1, 4):
            with (STORAGE / "queue.log").open("a") as log:
                proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
                (STORAGE / "queue.pid").write_text(str(proc.pid) + "\n")
                state = {"attempt": attempt, "max_attempts": 3, "coordinator_pid": proc.pid,
                         "status": "running", "started_utc": datetime.now(timezone.utc).isoformat()}
                write_json(state_path, state)
                code = proc.wait()
            status = HERE / "results.json"
            complete = status.exists() and json.loads(status.read_text()).get("complete")
            if code == 0 and complete:
                state["status"] = "complete"
            elif attempt < 3 and not list((STORAGE / "fits").glob("*/*/*/retries_exhausted.json")):
                state["status"] = "retrying"
            else:
                state["status"] = "failed"
            state.update(exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat())
            write_json(state_path, state)
            if state["status"] != "retrying":
                return 0 if state["status"] == "complete" else 1
            time.sleep(30)
    return 1


if __name__ == "__main__":
    sys.exit(main())
