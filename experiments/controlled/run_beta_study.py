"""Run the fixed DTAMI-C Parseval-coefficient sensitivity study."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL_ID = "dtami-c-controlled-v1"
BETAS = (0.0, 0.1, 0.5, 1.0)


def beta_slug(beta: float) -> str:
    return str(beta).replace(".", "p")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--betas", type=float, nargs="+", default=list(BETAS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "results" / "reproduced" / "beta_study",
    )
    args = parser.parse_args(argv)
    invalid = [value for value in args.betas if value < 0]
    if invalid:
        parser.error(f"beta values must be non-negative: {invalid}")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    run_script = HERE / "run_experiment.py"
    for beta in args.betas:
        output = args.output_dir / f"beta_{beta_slug(beta)}.json"
        command = [
            sys.executable,
            str(run_script),
            "--models",
            "dtami_c",
            "--seeds",
            *[str(seed) for seed in args.seeds],
            "--beta",
            str(beta),
            "--threads",
            str(args.threads),
            "--output",
            str(output),
        ]
        if args.quick:
            command.append("--quick")
        if args.resume:
            command.append("--resume")
        print("running", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        payload = json.loads(output.read_text())
        summary = next(row for row in payload["summary"] if row["model"] == "dtami_c")
        summaries.append({"beta": beta, **summary})

    combined = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scope": "Parseval-coefficient sensitivity",
        "seeds": args.seeds[:1] if args.quick else args.seeds,
        "quick": args.quick,
        "rows": summaries,
    }
    json_path = args.output_dir / "beta_study.json"
    csv_path = args.output_dir / "beta_study.csv"
    json_path.write_text(json.dumps(combined, indent=2) + "\n")
    with csv_path.open("w", newline="") as handle:
        fieldnames = sorted({key for row in summaries for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
