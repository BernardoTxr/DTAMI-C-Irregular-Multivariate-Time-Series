"""Verify held-out scores and generate the LaTeX table for the two synthetic protocols."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results")
SEEDS = list(range(2024, 2029))
EXPECTED = {"paper": (50, 17329), "upstream": (51, 10400)}
COLS = ("mse","mae")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def verified_results(root, protocol):
    folder = root / protocol
    fits = []
    manifest = folder / "protocol.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        expected_settings = {"fit_seeds": SEEDS, "batch_size": 128, "lr": 1e-4, "patience": 10,
                             "max_epochs": 2000, "eval_mode": "sparse" if protocol == "paper" else "half"}
        if any(meta.get(k) != val for k, val in expected_settings.items()):
            raise ValueError(f"These settings are for a pilot or a different experiment: {manifest}")
        signature = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    for seed in SEEDS:
        path = folder / str(seed) / "fit.json"
        if not path.is_file():
            continue
        fit = json.loads(path.read_text())
        if (fit["protocol"],fit["seed"],fit["model"]) != (protocol,seed,"DTAMI-C"):
            raise ValueError(f"Unexpected fit at {path}")
        if not manifest.exists() or signature != fit["signature"] or fit["parameters"] != 17281:
            raise ValueError(f"Protocol mismatch in {path}")
        if hashlib.sha256(path.with_name("best.pt").read_bytes()).hexdigest() != fit["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch in {path}")
        with np.load(path.with_name("test.npz"),allow_pickle=False) as data:
            noisy, pred, observed = data["noisy"],data["pred"],data["observed"]
            steps, count = EXPECTED[protocol]
            if noisy.shape != (400,steps) or pred.shape != noisy.shape or observed.shape != noisy.shape:
                raise ValueError(f"Unexpected test shape in {path}")
            if observed.dtype != np.bool_ or (~observed).sum() != count:
                raise ValueError(f"Unexpected support in {path}")
            if hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest() != fit["test_mask_sha256"]:
                raise ValueError(f"Mask mismatch at {path}")
            delta = (pred - noisy)[~observed].astype(np.float64)
            mse, mae = (delta**2).mean(), abs(delta).mean()
            score = fit["test"]["all"]
            if score["count"] != count or not np.allclose([mse,mae],[score[k] for k in COLS],rtol=1e-7,atol=1e-8):
                raise ValueError(f"Saved predictions and reported errors differ at {path}")
        fits.append(fit)
    info = {"completed_seeds":[f["seed"] for f in fits], "required_seeds":SEEDS}
    if not fits or len(fits) < len(SEEDS):
        return info
    if len({(f["test_mask_sha256"], f["signature"], f["parameters"]) for f in fits}) != 1:
        raise ValueError(f"Inconsistent test support or training settings in {folder}")
    info.update(parameters=fits[0]["parameters"],scored_values=EXPECTED[protocol][1])
    info["per_seed"] = [
        {"seed":f["seed"], "selected_epoch":f["selected_epoch"],
         "mse":f["test"]["all"]["mse"], "mae":f["test"]["all"]["mae"]} for f in fits
    ]
    info["test_mask_sha256"] = fits[0]["test_mask_sha256"]
    info["protocol_sha256"] = fits[0]["signature"]
    for key in COLS:
        values = [f["test"]["all"][key] for f in fits]
        info[key] = dict(mean=statistics.mean(values),sd=statistics.stdev(values))
    return info


def make_table(results, reference):
    lines = [r"\begin{table}[pos=!htbp]",r"\centering\small",
        r"\caption{Point-prediction errors on 400 held-out synthetic trajectories. "
        r"The \dtami{} entries give the mean and sample standard deviation over five initializations. "
        r"The HeTVAE values come from the authors' executed notebook (one fit) \citep{shukla2022notebook}.}",
        r"\label{tab:shukla-synthetic}",r"\begin{tabular}{llrr}",r"\toprule",
        r"Test grid and context & Method & MSE & MAE \\",r"\midrule"]
    ref = {k:reference["test_log"]["mean_"+k] for k in COLS}
    comparison = results["upstream"]
    def cells(info, which):
        vals=[]
        for k in COLS:
            if which == "reference":
                field = f"{ref[k]:.4f}"
            elif k in info:
                field = f"{info[k]['mean']:.4f} $\\pm$ {info[k]['sd']:.4f}"
            else:
                vals.append(r"\textemdash"); continue
            if which in ("reference","upstream") and k in comparison:
                ref_better = ref[k] < comparison[k]["mean"]
                command = r"\textbf" if ref_better == (which=="reference") else r"\underline"
                field = command + "{"+field+"}"
            vals.append(field)
        return " & ".join(vals) + r" \\"
    lines += [r"50 points, 3--10 visible & \dtami{} & " + cells(results["paper"],"paper"),
              r"\midrule",
              r"51 points, 25 visible & HeTVAE & "+cells(None,"reference"),
              r" & \dtami{} & "+cells(comparison,"upstream"),
              r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fits",type=Path,default=ROOT/"storage/shukla_synthetic/full")
    cli.add_argument("--results",type=Path,default=RESULTS)
    cli.add_argument("--paper-dir",type=Path)
    cli.add_argument("--require-complete",action="store_true")
    args = cli.parse_args()
    reference=json.loads((RESULTS/"reported.json").read_text())
    gathered={p:verified_results(args.fits,p) for p in EXPECTED}
    if args.require_complete and any(x["completed_seeds"] != SEEDS for x in gathered.values()):
        raise SystemExit("Waiting for all ten final fits.")
    summary=dict(dtami_c=gathered,reported_hetvae=reference)
    table=make_table(gathered,reference)
    write(args.results/"comparison.json",json.dumps(summary,indent=2,allow_nan=False)+"\n")
    write(args.results/"table.tex",table)
    if args.paper_dir:
        write(args.paper_dir/"tables/shukla_synthetic.tex",table)
