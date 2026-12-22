"""Extract the nine PhysioNet rows from the ICLR 2022 paper's first table."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
COLUMNS = ("nll", "mae", "mse")
MODELS = ("Mean Imputation", "Forward Imputation", "Single-Task GP", "Multi-Task GP",
          "HVAE RNN", "HVAE RNN-ODE", "HVAE ODE-RNN-ODE", "HTVAE mTAN", "HeTVAE")


def extract(pdf):
    page = subprocess.check_output(["pdftotext","-layout","-f","8","-l","8",str(pdf),"-"],text=True)
    table = page.split("Table 1: Interpolation performance on PhysioNet.")[1].split("Table 2:")[0]
    rows = []
    for model in MODELS:
        line, = (l for l in table.splitlines() if re.match(r"^\s*"+re.escape(model)+r"\s{2,}",l))
        fields = re.split(r"\s{2,}",line.strip())[1:]
        if len(fields) != 3:
            raise ValueError(f"Unexpected columns for {model}")
        row = {"model":model}
        for key, cell in zip(COLUMNS,fields,strict=True):
            if cell in ("−","-"):
                row[key] = None
                continue
            match = re.fullmatch(r"(\d+\.\d{4})\s*±\s*(\d+\.\d{4})",cell)
            if not match:
                raise ValueError(f"Unrecognized cell {cell}")
            row[key] = {"value":match[1],"reported_spread":match[2]}
        rows.append(row)
    return {
        "publication":"Shukla and Marlin, ICLR 2022, Table 1, p. 8",
        "url":"https://arxiv.org/pdf/2107.11350#page=8",
        "pdf_sha256":hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "upstream":"https://github.com/reml-lab/hetvae/tree/78296e28f0daa592b4bfa63076d23fd6d75b1c9f",
        "rows":rows,
    }


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paper",type=Path)
    cli.add_argument("--out",type=Path,default=RESULTS / "published_table1.json")
    args=cli.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(extract(args.paper),indent=2)+"\n")
