"""Combine the published Table 1 rows with five verified DTAMI-C evaluations."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from .reference import COLUMNS, RESULTS, ROOT

SEEDS = (1, 2, 3, 4, 5)
TEST_COUNT = 351694


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def verified(fits_dir):
    from .data import DIM, load_cohort

    paths = [fits_dir / str(seed) / "fit.json" for seed in SEEDS]
    if not all(path.exists() for path in paths):
        return None
    meta = json.loads((fits_dir / "protocol.json").read_text())
    signature = hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    if meta["settings"] != {"width":64,"batch_size":128,"lr":0.001,"patience":10,"max_epochs":300} or meta["fit_seeds"] != list(SEEDS):
        raise ValueError("These fits use a different experimental protocol.")
    cohort = load_cohort()
    batch = cohort.splits["test"].numpy()
    requested = ~cohort.eval_masks("test").numpy()[:, :, None]
    scored = batch[:, :, DIM:2*DIM].astype(bool) & requested
    target = batch[:, :, :DIM][scored]
    if len(target) != TEST_COUNT:
        raise ValueError("Unexpected test mask")
    records = []
    for seed, path in zip(SEEDS,paths,strict=True):
        info = json.loads(path.read_text())
        if (info["seed"], info["model"], info["test"]["count"]) != (seed,"DTAMI-C",TEST_COUNT):
            raise ValueError(f"Unexpected fit at {path}")
        if info["signature"] != signature or info["parameters"] != 35241:
            raise ValueError(f"Incompatible configuration at {path}")
        for fname, key in (("predictions.npz","predictions_sha256"),("best.pt","checkpoint_sha256")):
            if hashlib.sha256(path.with_name(fname).read_bytes()).hexdigest() != info[key]:
                raise ValueError(f"Changed {fname} in {path.parent}")
        with np.load(path.with_name("predictions.npz"),allow_pickle=False) as archive:
            pred = archive["pred"]
        if pred.shape != target.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid prediction array")
        residual = (pred - target).astype(np.float64)
        mse, mae = (residual ** 2).mean(), abs(residual).mean()
        if not np.allclose([mse,mae],[info["test"]["mse"],info["test"]["mae"]],rtol=1e-7):
            raise ValueError(f"Scores failed to reproduce for seed {seed}")
        records.append(dict(seed=seed,mae=mae,mse=mse,best_epoch=info["best_epoch"],
                            signature=info["signature"],parameters=info["parameters"]))
    if len({(r["signature"],r["parameters"]) for r in records}) != 1:
        raise ValueError("Training protocol or model changed among fits.")
    summary = {"model":"DTAMI-C","nll":None,"per_seed":records,"test_count":len(target),
               "test_support_sha256":hashlib.sha256(np.ascontiguousarray(scored).tobytes()).hexdigest()}
    for metric in ("mse","mae"):
        values = [r[metric] for r in records]
        summary[metric] = {"value":statistics.mean(values),"sample_sd":statistics.stdev(values)}
    return summary


def make_table(published, measured):
    rows = list(published["rows"])
    rows.append(measured or {"model":"DTAMI-C",**dict.fromkeys(COLUMNS)})
    ranks = {}
    for key in COLUMNS:
        vals = sorted({float(r[key]["value"]) for r in rows if r[key]})
        ranks[key] = vals[:2]

    def formatted(row, key):
        cell = row[key]
        if cell is None:
            return r"\textemdash"
        value = float(cell["value"])
        spread = float(cell.get("sample_sd",cell.get("reported_spread")))
        text = f"{value:.4f} $\\pm$ {spread:.4f}"
        if value in ranks[key]:
            cmd = (r"\textbf",r"\underline")[ranks[key].index(value)]
            return cmd+"{"+text+"}"
        return text

    lines = [r"\begin{table}[pos=!htbp]",r"\centering\small",
        r"\caption{Interpolation on PhysioNet Challenge 2012. A random sample of \(\lfloor n/2\rfloor\) of each stay's \(n\) observed timestamps forms the context. Errors are pooled over recorded values withheld at the remaining timestamps. The comparator values and dispersions are from Table~1 of \citet{shukla2022hetvae}. The \dtami{} row gives means \(\pm\) sample standard deviations across five fits. A dash indicates that negative log-likelihood is undefined for the point prediction. Bold and underlined values mark the lowest and second-lowest results in each column.}",
        r"\label{tab:shukla-physionet}",r"\begin{tabular}{lrrr}",r"\toprule",
        r"Method & Negative log-likelihood & Mean absolute error & Mean squared error \\",r"\midrule"]
    for row in rows:
        if row["model"] == "DTAMI-C":
            lines.append(r"\midrule")
        lines.append(row["model"] + " & " + " & ".join(formatted(row,key) for key in COLUMNS)+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}",r"\end{table}"]
    return "\n".join(lines)+"\n"


def make_outcome(published, measured):
    if measured is None:
        return "% Populated after the five fits finish.\n"
    ranking = {}
    for key in ("mae", "mse"):
        val = measured[key]["value"]
        ranking[key] = 1 + sum(float(row[key]["value"]) < val for row in published["rows"] if row[key])
    ordinals = ("first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth")
    return (f"Across five fits, \\dtami{{}} achieved a mean MAE of {measured['mae']['value']:.4f} "
            f"and a mean MSE of {measured['mse']['value']:.4f}. "
            f"It ranked {ordinals[ranking['mae']-1]} for MAE and {ordinals[ranking['mse']-1]} for MSE among the ten methods.\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fits",type=Path,default=ROOT / "storage/shukla_physionet/full")
    cli.add_argument("--paper-dir",type=Path)
    cli.add_argument("--require-complete",action="store_true")
    args = cli.parse_args()
    published = json.loads((RESULTS / "published_table1.json").read_text())
    measured = verified(args.fits)
    if args.require_complete and measured is None:
        raise SystemExit("Waiting for all five completed fits.")
    table = make_table(published,measured)
    atomic_text(RESULTS / "table.tex",table)
    atomic_text(RESULTS / "comparison.json",json.dumps({"reference":published,"measured":measured},indent=2,allow_nan=False)+"\n")
    outcome = make_outcome(published,measured)
    atomic_text(RESULTS / "outcome.tex",outcome)
    if args.paper_dir:
        atomic_text(args.paper_dir / "tables/shukla_physionet.tex",table)
        atomic_text(args.paper_dir / "tables/shukla_physionet_outcome.tex",outcome)
