"""Summarize frozen held-out scores and export the prespecified first trajectory."""
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from run import METHODS, P, RESULTS, dataset, digest, make_model, predict, signal, sources, write_json

T_CRIT_DF4 = 2.7764451051977987


def describe(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = T_CRIT_DF4 * sd / math.sqrt(len(values))
    return dict(mean=mean, sd=sd, ci95=[mean-half, mean+half])


def first_example():
    batch = [v[:1] for v in dataset("test")]
    x, mask, t, q, y = batch
    seed = P["seeds"][0]
    with torch.no_grad():
        predictions = {"Zero": torch.zeros_like(y), "Persistence": x[:, -1:].expand_as(y)}
        for key, name in METHODS.items():
            model = make_model(key)
            model.load_state_dict(torch.load(RESULTS / str(seed) / f"{key}.pt", weights_only=True, map_location="cpu"))
            model.eval()
            predictions[name] = predict(model, key, batch, False)[0]
        anchor_phase = torch.atan2(y[:, :1, 1], y[:, :1, 0])
        amplitude = y[:, :1].norm(dim=-1) * torch.exp(P["signal"]["decay_per_time"] * q[:, :1])
        phase = anchor_phase - 2*math.pi*P["signal"]["cycles_per_time"]*q[:, :1]
        clean_prefix = signal(t, amplitude, phase)
    return dict(split="test", series_index=0, training_seed=seed, context_times=t[0].tolist(),
        context_values=x[0].tolist(), context_observed=mask[0].bool().tolist(), clean_context=clean_prefix[0].tolist(),
        future_times=q[0].tolist(), clean_future=y[0].tolist(), predictions={n: v[0].tolist() for n,v in predictions.items()})


def main():
    torch.set_num_threads(1)
    seeds=P["seeds"]
    docs=[json.loads((RESULTS/str(s)/"test.json").read_text()) for s in seeds]
    assert all(r["seed"]==s and r["sources"]==sources() for r,s in zip(docs,seeds))
    assert all(len(r["scores"])==15 and len(r["composition"])==9 and r["n_test"]==256 for r in docs)
    scores=[]
    paired=[]
    composition=[]
    for lo,hi in P["query"]["lead_bands"]:
        band=f"({lo},{hi}]"
        all_models={}
        for name in P["methods"]:
            arr=[next(row for row in doc["scores"] if row["band"]==band and row["model"]==name) for doc in docs]
            all_models[name]=arr
            for metric in ("mse","nmse"):
                vals=[row[metric] for row in arr]
                for seed,val in zip(seeds,vals):
                    with np.load(RESULTS/str(seed)/"trajectory_errors.npz") as errors:
                        a=errors[f"{name}_{lo}_{hi}_{metric}"]
                        assert a.shape==(256,) and np.all(np.isfinite(a))
                        assert np.isclose(val, a.mean(), rtol=2e-6, atol=1e-8)
                scores.append(dict(model=name,band=band,metric=metric,values=vals,**describe(vals)))
        for name in P["methods"][1:]:
            for metric in ("mse","nmse"):
                differences=[a[metric]-b[metric] for a,b in zip(all_models["DTAMI-C"],all_models[name])]
                paired.append(dict(first="DTAMI-C",second=name,band=band,metric=metric,
                                   values=differences,**describe(differences)))
    for lead in P["endpoints"]:
        for k in P["subdivisions"]:
            rows=[next(c for c in r["composition"] if c["lead"]==lead and c["subdivisions"]==k) for r in docs]
            composition.append(dict(lead=lead,subdivisions=k,**{
                metric:describe([c[metric] for c in rows])
                for metric in ("relative_state_error","decoded_error_relative_to_truth_rms")}))
    fit={}
    for key,name in METHODS.items():
        rows=[json.loads((RESULTS/str(s)/f"{key}_fit.json").read_text()) for s in seeds]
        assert len({r["n_parameters"] for r in rows})==1
        fit[name]=dict(parameters=rows[0]["n_parameters"], best_epochs=[r["best_epoch"] for r in rows],
            best_validation_mse=[r["validation_mse"] for r in rows], train_seconds=[r["train_seconds"] for r in rows])
    summary=dict(study=P["study"],seeds=seeds,scope="fixed test set; uncertainty across training seeds",
        n_test=docs[0]["n_test"], runtime=docs[0]["runtime"], sources=sources(), summary_script_sha256=digest(Path(__file__)),
        score_summary=scores,paired_differences=paired,composition=composition,fit=fit)
    write_json(RESULTS/"summary.json",summary)
    write_json(RESULTS/"example.json",first_example())


if __name__=="__main__":
    main()
