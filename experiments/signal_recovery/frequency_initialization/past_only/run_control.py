"""Access-matched control for training-informed two-sided interpolation."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_initialization as parent
from past_only import forecast, prefix
from fit import P, Model, config, digest, score, split

PLAN=json.loads((HERE/"protocol.json").read_text())
CENTER=HERE/PLAN["centers"]
PREFIX_DRIVER=HERE.parents[1]/"validation_patience/past_only.py"


def verify():
    hashes={str(CENTER.name): digest(CENTER), "run_initialization.py": digest(Path(parent.__file__)),
            "past_only.py": digest(PREFIX_DRIVER), "engine.py": digest(Path(parent.engine.__file__)),
            "run_control.py": digest(Path(__file__)), "protocol.json": digest(HERE/"protocol.json")}
    if (hashes[CENTER.name] != PLAN["centers_sha256"] or hashes["run_initialization.py"] != PLAN["common_informed_driver_sha256"]
            or hashes["past_only.py"] != PLAN["past_only_driver_sha256"] or hashes["engine.py"] != parent.PLAN["engine_sha256"]):
        raise ValueError("frozen prefix center or shared code mismatch")
    saved=json.loads(CENTER.read_text())
    if (saved["n_train"], saved["visible_per_trajectory"]) != (384,24) or len(saved["model"]["f"])!=3:
        raise ValueError("prefix center provenance mismatch")
    if parent.PLAN["jitter_half_width_cycles_per_time"]!=.5 or parent.PLAN["jitter_seed_offset"]!=84171:
        raise ValueError("unexpected jitter settings")
    return hashes


def initialize(seed, cfg):
    with patch.object(parent,"CENTER_PATH",CENTER):
        return parent.informed(cfg,seed)


def train(seed, directory):
    hashes=verify()
    seen=[]
    def factory(cfg):
        model, state=initialize(seed,cfg)
        seen.append(state)
        return model
    train, val = prefix(split("train")),prefix(split("validation"))
    with patch.object(parent.engine,"Model", factory):
        model, trace=parent.engine.fit_model(seed,train,val,config(),batch_size=P["batch_size"],
                                            learning_rate=P["adam_lr"],predict=forecast)
    if len(seen)!=1:
        raise AssertionError("unexpected model construction")
    parent.blind.check_stopping(trace)
    path=directory/f"seed_{seed}.pt"
    torch.save(model.state_dict(),path)
    parent.write(directory/f"seed_{seed}.json",dict(seed=seed,hashes=hashes,sha256=digest(path),
                 initialization=seen[0],trace=trace))
    print(seed,trace["reduction_epoch"],trace["selected_epoch"],trace["stopped_epoch"],flush=True)


def evaluate(directory):
    hashes=verify()
    records=[]
    for seed in PLAN["seeds"]:
        r=json.loads((directory/f"seed_{seed}.json").read_text())
        if digest(directory/f"seed_{seed}.pt")!=r["sha256"] or r["hashes"]!=hashes:
            raise ValueError("prefix checkpoint or source changed")
        parent.blind.check_stopping(r["trace"])
        if r["trace"]["selected_epoch"]!=1+int(np.argmin(r["trace"]["validation_trace"])):
            raise ValueError("invalid checkpoint selection")
        records.append(r)
    reference=json.loads((HERE.parent/"results/summary.json").read_text())
    if reference["sources"]!=parent.sources() or reference["test_seed"]!=PLAN["holdout_seed"] or reference["n_test"]!=PLAN["n_test"]:
        raise ValueError("informed two-sided comparison uses different provenance")
    with patch.dict(P["split_seeds"],{"test":PLAN["holdout_seed"]}), patch.dict(P["split_sizes"],{"test":PLAN["n_test"]}):
        test=split("test")
    batch=prefix(test)
    if set(batch)!={"left","times","query_times","y"}:
        raise AssertionError("unexpected information in prefix input")
    rows=[]
    for r in records:
        seed=r["seed"]
        torch.manual_seed(seed)
        model,initial=initialize(seed,config())
        if initial!=r["initialization"]:
            raise ValueError("prefix initialization replay mismatch")
        spec0=parent.spectral(model.theta.detach().double().numpy(),model.log_radius.detach().double().numpy())
        two_fit=json.loads((HERE.parent/"results"/f"seed_{seed}_fit.json").read_text())
        for key in ["unmodified_initial_sha256","non_theta_sha256","jitter"]:
            if initial[key]!=two_fit["initialization"][key]:
                raise ValueError(f"{seed} arms differ in {key}")
        model.load_state_dict(torch.load(directory/f"seed_{seed}.pt",weights_only=True,map_location="cpu"),strict=True)
        model.eval()
        with torch.no_grad():
            pred=forecast(model,batch)[0]
            other=forecast(model,{**batch,"y":torch.full_like(batch["y"],123)})[0]
            if not torch.equal(pred,other):
                raise AssertionError("hidden labels affect past-only forecasts")
        spec=parent.spectral(model.theta.detach().double().numpy(),model.log_radius.detach().double().numpy())
        comparison=next(x for x in reference["records"] if x["seed"]==seed)
        archive=HERE.parent/"results"/f"seed_{seed}_holdout.npz"
        if digest(archive)!=comparison["arrays_sha256"]:
            raise ValueError("two-sided prediction archive mismatch")
        with np.load(archive,allow_pickle=False) as data:
            two=data["informed_pred"]
        target=test["clean"].double()
        per=(pred.double()-target).square().mean((1,2)).numpy()
        two_per=(torch.from_numpy(two).double()-target).square().mean((1,2)).numpy()
        if not np.isclose(two_per.mean(),comparison["informed"]["selected"]["clean_mse"],rtol=1e-12):
            raise ValueError("two-sided score mismatch")
        out=directory/f"seed_{seed}_holdout.npz"
        np.savez_compressed(out,past_only_pred=pred.numpy(),past_only_series_mse=per,two_sided_series_mse=two_per)
        trace=r["trace"]
        rows.append(dict(seed=seed,initial=spec0,selected=spec,frequency_centers=initial["centers"],
                         clean_channel_mse=float(per.mean()),two_sided_clean_channel_mse=float(two_per.mean()),
                         paired_two_minus_past=float((two_per-per).mean()),scores=score(pred,test),
                         selected_epoch=trace["selected_epoch"],reduction_epoch=trace["reduction_epoch"],
                         stopped_epoch=trace["stopped_epoch"],training_seconds=trace["training_cpu_seconds"],
                         sha256=r["sha256"],holdout_archive_sha256=digest(out)))
    def stats(x):
        return {"mean":float(np.mean(x)),"sample_sd":float(np.std(x,ddof=1))}
    report=dict(holdout_seed=PLAN["holdout_seed"],test_trajectories=PLAN["n_test"],records=rows,
                past_only_clean_gap_mse=stats([r["clean_channel_mse"] for r in rows]),
                two_sided_clean_gap_mse=stats([r["two_sided_clean_channel_mse"] for r in rows]),
                paired_two_minus_past_mse=stats([r["paired_two_minus_past"] for r in rows]),
                seeds_two_sided_lower=sum(r["paired_two_minus_past"]<0 for r in rows),
                fitted_frequency_mae=stats([r["selected"]["frequency_mae"] for r in rows]),
                all_three_within_tolerance_count=sum(r["selected"]["all_three"] for r in rows),
                sources=hashes)
    parent.write(directory/"summary.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ["records","sources"]},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","fit","evaluate"))
    parser.add_argument("--seed",type=int,choices=PLAN["seeds"])
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action=="check":
        print(verify())
        torch.manual_seed(2024)
        print(initialize(2024,config())[1])
    else:
        args.output.mkdir(exist_ok=True,parents=True)
        if args.action=="fit":
            if args.seed is None:
                parser.error("--seed required to fit")
            train(args.seed,args.output)
        else:
            evaluate(args.output)
