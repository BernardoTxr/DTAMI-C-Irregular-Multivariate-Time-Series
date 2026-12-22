"""Read the reported HeTVAE test scores from the authors' executed notebook."""
import argparse
import hashlib
import json
from pathlib import Path
import re

NOTEBOOK = "src/synthetic_data_interpolation.ipynb"
COMMIT = "cb45e0996b47dbcb279e5afae497ff8744f78972"
SHA256 = "0e62e63373ffc2501af70379cb45907f998f48759e0dd30b8f3e5d11ec88a006"
ROOT = Path(__file__).resolve().parents[2]


def extract(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("The executed notebook differs from the archived authors' version.")
    cells = json.loads(raw)["cells"]
    cell, = (c for c in cells if "for itr in range(1, args.niters + 1)" in "".join(c["source"]))
    output = "".join("".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream")
    if "[(val_loader, 5), (test_loader, 100)]" not in "".join(cell["source"]):
        raise ValueError("Could not verify the order of the validation and test lines.")
    _, validation, test = output[output.rindex("Iter: 2000,"):].strip().splitlines()
    def metrics(line):
        values = {k:float(v) for k,v in re.findall(r"(\w+): (-?\d+\.\d+)", line)}
        if set(values) != {"nll","mse","mae","mean_mse","mean_mae"}:
            raise ValueError(f"Incomplete evaluation line: {line}")
        return values
    return {
        "notebook": f"https://github.com/reml-lab/hetvae/blob/{COMMIT}/{NOTEBOOK}",
        "notebook_sha256": SHA256,
        "paper": "https://openreview.net/pdf?id=Az7opqbQE-3",
        "model": "HeTVAE (notebook configuration)", "model_seed": 0, "epoch": 2000,
        "mse_objective_weight": 0.0, "test_latent_samples": 100,
        "test_trajectories": 400, "grid_points": 51, "observed_points": 25,
        "validation_log": metrics(validation), "test_log": metrics(test),
        "point_prediction_metrics": ["mean_mse","mean_mae"],
        "qualitative_comparators": ["STGP","HTVAE mTAN","HeTVAE"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream",type=Path,default=ROOT / "storage/source_snapshots/hetvae")
    cli.add_argument("--output",type=Path,default=Path(__file__).with_name("results") / "reported.json")
    args = cli.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(extract(args.upstream / NOTEBOOK),indent=2)+"\n")
