"""Rank held-out channel-1 gap errors for the peak-initialized two-sided checkpoint."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from run_initialization import HERE, PLAN, P, Model, config, digest, estimate, extract, sources, split
from ranked_figure_data import simulator_for_plot


def build(results):
    seed = PLAN["seeds"][0]
    test_seed, count = PLAN["new_test_seed"], PLAN["new_test_series"]
    summary_file = results / "summary.json"
    summary = json.loads(summary_file.read_text())
    row = next(item for item in summary["records"] if item["seed"] == seed)
    weights = results / f"seed_{seed}.pt"
    archive_path = results / f"seed_{seed}_holdout.npz"
    if summary["sources"] != sources() or row["informed"]["checkpoint_sha256"] != digest(weights) or row["arrays_sha256"] != digest(archive_path):
        raise ValueError("prediction or checkpoint lineage mismatch")
    with patch.dict(P["split_seeds"], {"test": test_seed}), patch.dict(P["split_sizes"], {"test": count}):
        test = split("test")
    inputs = extract(test)
    inputs["y"] = torch.zeros_like(inputs["y"])
    model = Model(config()).eval()
    model.load_state_dict(torch.load(weights, weights_only=True,map_location="cpu"), strict=True)
    with torch.no_grad():
        pred = estimate(model, inputs)[0].numpy()
    with np.load(archive_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(pred, archive["informed_pred"])
    truth = test["clean"].numpy()
    sq = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
    if not np.isclose(sq.mean(),row["informed"]["selected"]["clean_mse"],rtol=1e-12):
        raise ValueError("MSE mismatch")
    rmse_by_track_channel = np.sqrt(sq.mean(axis=1))
    ordered = np.argsort(rmse_by_track_channel[:,0], kind="stable")
    ranks = np.array([int(np.flatnonzero(ordered == 0)[0])+1, math.ceil(.5*count), math.ceil(.9*count)])
    chosen = ordered[ranks-1]
    errors = rmse_by_track_channel[chosen,0]
    for i,rank,value in zip(chosen,ranks,errors,strict=True):
        scores=rmse_by_track_channel[:,0]
        if 1+(scores<value).sum()+((scores==value)&(np.arange(count)<i)).sum()!=rank:
            raise AssertionError("rank mismatch")
    dense_t=np.linspace(0,2,801)
    dense=simulator_for_plot(test_seed,count,test,chosen,dense_t)
    times=test["t_all"].numpy()[chosen,:,0]
    noisy=test["noisy_all"].numpy()[chosen]
    nleft, ngap, nright=P["point_counts"]
    ctx=np.r_[0:nleft,nleft+ngap:nleft+ngap+nright]
    query_t=test["y_mark"].numpy()[chosen,:,0]
    out=results/"figure2_ranked_examples.npz"
    np.savez_compressed(out,case_labels=np.array(["original","p50","p90"]),empirical_percentile=100*ranks/count,
                        ranks=ranks,test_ids=chosen,rmse=errors,t_all=times,noisy_all=noisy,
                        clean_all=test["clean_all"].numpy()[chosen],query_t=query_t,pred=pred[chosen],
                        clean_query=truth[chosen],context_t=times[:,ctx],context_noisy=noisy[:,ctx],
                        dense_t=dense_t,dense_clean_ch1=dense,ranked_test_ids=ordered,
                        cohort_rmse_by_track_channel=rmse_by_track_channel)
    peaks=[]
    for j,i in enumerate(chosen):
        k=int(np.argmax(truth[i,:,0]))
        peaks.append(dict(test_id=int(i),time=float(query_t[j,k]),clean=float(truth[i,k,0]),prediction=float(pred[i,k,0])))
    record={"method":"peak-initialized two-sided DTAMI-C","training_seed":seed,"holdout_seed":test_seed,
            "holdout_tracks":count,"channel":"first mixed observed channel (zero-based column 0)",
            "selection":"Original ID 0, nearest ranks ceil(.5*n) and ceil(.9*n) by ascending channel-1 eight-query clean RMSE, ties in index order.",
            "case_labels":["original","p50","p90"],"target_percentiles":[None,50,90],
            "one_based_ranks":ranks.tolist(),"zero_based_test_ids":chosen.tolist(),"channel_1_rmse":errors.tolist(),
            "observed_query_clean_maxima":peaks,"dense_curve":"Exact generator amplitudes and phases replayed only after inference and ranking; clean samples verified bitwise across the entire cohort.",
            "hashes":{f.name:digest(f) for f in [weights,archive_path,summary_file,Path(__file__),Path(simulator_for_plot.__code__.co_filename),out]}}
    (results/"figure2_ranked_examples.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k!="hashes"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    build(parser.parse_args().results)
