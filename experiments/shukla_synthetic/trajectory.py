"""Export the notebook's first illustrated test case from the preselected DTAMI-C fit."""
import argparse
from pathlib import Path
import math
import shutil

import numpy as np

from . import data
from .report import ROOT, RESULTS, write


def export(fit, out):
    cohort = data.load_cohort("upstream")
    first = cohort.splits["test"][0].item()
    with np.load(fit/"examples.npz",allow_pickle=False) as archive:
        if archive["ids"][0] != first:
            raise ValueError("Unexpected trajectory order")
        t = archive["time"]
        clean = archive["clean"][0]
        noisy = archive["noisy"][0]
        np.testing.assert_array_equal(t,cohort.times.numpy())
        np.testing.assert_array_equal(clean,cohort.clean[first].numpy())
        np.testing.assert_array_equal(noisy,cohort.values[first].numpy())
        series=[clean]
        for n in (3,10,20):
            mask = archive[f"observed_{n}"][0]
            np.testing.assert_array_equal(mask,cohort.eval_masks("test",n)[0].numpy())
            pred = archive[f"pred_{n}"][0]
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite prediction")
            series.extend([noisy[mask],pred[~mask]])
            rows=["time clean observed predicted"]
            for i, time in enumerate(t):
                obs = f"{noisy[i]:.8f}" if mask[i] else "nan"
                fitted = "nan" if mask[i] else f"{pred[i]:.8f}"
                rows.append(f"{time:.8f} {clean[i]:.8f} {obs} {fitted}")
            write(out/f"shukla_{n}.dat","\n".join(rows)+"\n")
    lo = min(float(x.min()) for x in series)
    hi = max(float(x.max()) for x in series)
    step = next(s for s in (.1,.2,.25,.5,1,2,5) if (hi-lo)/s <= 5)
    lower=math.floor((lo-step*.10)/step)*step
    upper=math.ceil((hi+step*.10)/step)*step
    write(out/"shukla_limits.tex",rf"\pgfplotsset{{shukla limits/.style={{ymin={lower:g},ymax={upper:g},ytick distance={step:g}}}}}"+"\n")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fit",type=Path,default=ROOT/"storage/shukla_synthetic/full/upstream/2024")
    cli.add_argument("--results",type=Path,default=RESULTS)
    cli.add_argument("--paper-dir",type=Path)
    args=cli.parse_args()
    export(args.fit,args.results)
    if args.paper_dir:
        for name in ("shukla_3.dat","shukla_10.dat","shukla_20.dat","shukla_limits.tex"):
            shutil.copyfile(args.results/name,args.paper_dir/"figs"/name)
        shutil.copyfile(Path(__file__).with_name("trajectory.tex"),args.paper_dir/"figs/shukla_trajectory.tex")
