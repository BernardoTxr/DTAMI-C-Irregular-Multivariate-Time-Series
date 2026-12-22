"""Export the verified held-out waveform examples as PGFPlots data tables."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def write_waveform_data(outdir, results, start, end):
    outdir = Path(outdir)
    results = Path(results)
    source = results / "figure2_ranked_examples.npz"
    metadata = json.loads((results / "figure2_ranked_examples.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["figure_data_sha256"]:
        raise ValueError("Selected example archive differs from the verified signed-latent fit.")
    with np.load(source, allow_pickle=False) as data:
        if data["percentiles"].tolist() != [10, 90] or data["ranks"].tolist() != [20, 173]:
            raise ValueError("Expected nearest-rank 10th/90th percentiles from 192 trajectories.")
        for row, name in enumerate(("p10", "p90")):
            queries = data["query_t"][row]
            context = data["context_t"][row]
            prediction = data["pred"][row, :, 0]
            target = data["clean_query"][row, :, 0]
            if not (((queries >= start) & (queries < end)).all()
                    and ((context < start) | (context >= end)).all()):
                raise ValueError("Waveform example is inconsistent with its withheld interval.")
            rmse = np.sqrt(np.mean((prediction.astype(float) - target.astype(float)) ** 2))
            np.testing.assert_allclose(rmse, data["rmse"][row], rtol=1e-10)
            series = (("clean", data["dense_t"], data["dense_clean_ch1"][row]),
                      ("observed", context, data["context_noisy"][row, :, 0]),
                      ("predicted", queries, prediction))
            for kind, times, values in series:
                np.savetxt(outdir / f"waveform_{name}_{kind}.dat", np.column_stack((times, values)),
                           header="time value", comments="", fmt="%.16g")
        (outdir / "waveform_labels.tex").write_text(
            "\\def\\studyGapStart{" + f"{start:g}" + "}\n"
            "\\def\\studyGapEnd{" + f"{end:g}" + "}\n"
            "\\def\\studyLowerRMSE{" + f"{data['rmse'][0]:.3f}" + "}\n"
            "\\def\\studyUpperRMSE{" + f"{data['rmse'][1]:.3f}" + "}\n")
    shutil.copyfile(Path(__file__).with_name("signal_recovery_waveforms.tex"),
                    outdir / "signal_recovery_waveforms.tex")
