"""Refit peak-initialized two-sided DTAMI-C on each shifted spectrum."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
import run_initialization as parent
from fit import Model, config, estimate, extract, check_controls

loader=importlib.util.spec_from_file_location("shifted_corpus_generator",BASE/"spectrum_shift"/"experiment.py")
corpora=importlib.util.module_from_spec(loader)
loader.loader.exec_module(corpora)
PLAN=json.loads((HERE/"protocol.json").read_text())


def file_sources():
    paths={k:parent.digest(BASE/k) for k in PLAN["source_sha256"]}
    if paths!=PLAN["source_sha256"]:
        raise ValueError("Frozen experiment sources changed")
    return dict(generator_and_model=corpora.sources(),experiment=paths,
        this_protocol=parent.digest(HERE/"protocol.json"),driver=parent.digest(Path(__file__)))


def centers(corpus):
    record=BASE/"classical_reference"/"results"/"spectrum_shift"/f"fit_{corpus}.json"
    if parent.digest(record)!=PLAN["center_sha256"][corpus]:
        raise ValueError(f"{corpus}: center file identity mismatch")
    f=np.array(json.loads(record.read_text())["f"])
    if f.shape!=(3,) or np.any(np.diff(f)<=0):
        raise ValueError("Expected three ascending training-derived estimates")
    return f


def construct(cfg, seed, f):
    model=Model(cfg)
    default_digest=parent.blind.initial_state_digest(model)
    non_theta=parent.non_frequency_digest(model)
    state=torch.random.get_rng_state()
    rng=np.random.default_rng(seed+PLAN["jitter_seed_offset"])
    w=PLAN["jitter_uniform_halfwidth_cycles"]
    offsets=rng.uniform(-w,w,len(f))
    with torch.no_grad():
        model.theta.copy_(torch.as_tensor(2*math.pi*(f+offsets),dtype=model.theta.dtype))
    if parent.non_frequency_digest(model)!=non_theta or not torch.equal(state,torch.random.get_rng_state()):
        raise ValueError("Unexpected change outside angular frequencies")
    return model,dict(training_frequency_centers=f.tolist(),jitter=offsets.tolist(),
        default_initial_sha256=default_digest,non_theta_sha256=non_theta,initial_sha256=parent.blind.initial_state_digest(model),
        theta_by_mode=model.theta.detach().double().tolist())


def batch_for(corpus, name):
    return corpora.split(corpora.triplets()[corpus],corpora.PLAN["split_seeds"][corpus],name)


def fit_seed(corpus, seed, output):
    sources=file_sources()
    f=centers(corpus)
    train=extract(batch_for(corpus,"train"))
    val=extract(batch_for(corpus,"validation"))
    captured=[]
    def factory(cfg):
        model,info=construct(cfg,seed,f)
        captured.append(info)
        return model
    with patch.object(parent.engine,"Model",factory):
        model,trace=parent.engine.fit_model(seed,train,val,config(),batch_size=corpora.PARENT["batch_size"],
                       learning_rate=corpora.PARENT["adam_lr"])
    if len(captured)!=1:
        raise ValueError("Expected one native initialization")
    parent.blind.check_stopping(trace)
    folder=output/corpus
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/f"seed_{seed}.pt"
    torch.save(model.state_dict(),file)
    parent.write(folder/f"seed_{seed}_fit.json",dict(corpus=corpus,seed=seed,initialization=captured[0],trace=trace,
                center_sha256=PLAN["center_sha256"][corpus],sources=sources,checkpoint_sha256=parent.digest(file)))
    print(corpus,seed,trace["selected_epoch"],trace["stopped_epoch"],flush=True)


def spectral(model, truth):
    angular=model.theta.detach().cpu().double().numpy()
    raw=np.abs(angular)/(2*math.pi)
    rates=-model.log_radius.detach().cpu().double().numpy()
    order=np.argsort(raw,kind="stable")
    f,d=raw[order],rates[order]
    errors=np.abs(f-truth)
    return dict(theta_rad_by_mode=angular.tolist(),frequency_by_mode=raw.tolist(),decay_by_mode=rates.tolist(),
                ascending_mode_indices=order.tolist(),frequency=f.tolist(),decay=d.tolist(),
                frequency_absolute_error=errors.tolist(),frequency_mae=float(errors.mean()),
                decay_mae=float(np.mean(np.abs(d-corpora.PARENT["decay_rates"]))),
                all_within_tolerance=bool(np.all(errors<=PLAN["tolerance_cycles"])))


def evaluate(output):
    sources=file_sources()
    records={}
    for c in PLAN["corpora"]:
        records[c]=[]
        for seed in PLAN["training_seeds"]:
            r=json.loads((output/c/f"seed_{seed}_fit.json").read_text())
            parent.blind.check_stopping(r["trace"])
            if (r["seed"]!=seed or r["corpus"]!=c or r["sources"]!=sources or r["center_sha256"]!=PLAN["center_sha256"][c]
                    or r["checkpoint_sha256"]!=parent.digest(output/c/f"seed_{seed}.pt")
                    or r["trace"]["selected_epoch"]!=1+int(np.argmin(r["trace"]["validation_trace"]))):
                raise ValueError(f"{c}: corrupt or mismatched fit {seed}")
            records[c].append(r)
    output_summary={}
    for c,group in records.items():
        test=batch_for(c,"test")
        batch=extract(test)
        truth=corpora.triplets()[c]
        f=centers(c)
        all_seeds=[]
        for r in group:
            seed=r["seed"]
            torch.manual_seed(seed)
            m,init=construct(config(),seed,f)
            if init!=r["initialization"]:
                raise ValueError("Initialization failed to replay")
            # Check this base construction and offsets against the same seed in the original-corpus intervention.
            original=json.loads((HERE.parent/"results"/f"seed_{seed}_fit.json").read_text())["initialization"]
            if (init["non_theta_sha256"]!=original["non_theta_sha256"] or init["jitter"]!=original["jitter"] or
                    init["default_initial_sha256"]!=original["unmodified_initial_sha256"]):
                raise ValueError("Unpaired base weights, initial radii, or jitter across corpora")
            initial=spectral(m,truth)
            weights=output/c/f"seed_{seed}.pt"
            state=torch.load(weights,map_location="cpu",weights_only=True)
            m.load_state_dict(state,strict=True)
            m.eval()
            with torch.no_grad():
                pred,linear,*_=estimate(m,batch)
                perturb=check_controls(m,batch,pred)
                independent=Model(config()).eval()
                independent.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
                if not torch.equal(estimate(independent,batch)[0],pred):
                    raise ValueError("Independent checkpoint replay disagrees")
            trained=spectral(m,truth)
            error=(pred.double()-test["clean"].double()).square().mean((1,2))
            linear_error=(linear.double()-test["clean"].double()).square().mean((1,2))
            archive=output/c/f"seed_{seed}_holdout.npz"
            np.savez_compressed(archive,prediction=pred.numpy(),series_mse=error.numpy(),linear_series_mse=linear_error.numpy())
            with np.load(archive) as a:
                np.testing.assert_array_equal(a["prediction"],pred.numpy())
            all_seeds.append(dict(seed=seed,initial=initial,trained=trained,selected_epoch=r["trace"]["selected_epoch"],
                stopped_epoch=r["trace"]["stopped_epoch"],clean_gap_mse=float(error.mean()),
                linear_gap_mse=float(linear_error.mean()),context_swaps=perturb,checkpoint_sha256=r["checkpoint_sha256"],
                holdout_archive_sha256=parent.digest(archive),perturbed_hidden_values_and_masks_exact=True))
        out=dict(corpus=c,truth=truth.tolist(),training_frequency_centers=f.tolist(),split_seeds=corpora.PLAN["split_seeds"][c],
                 records=all_seeds,mse_mean=float(np.mean([r["clean_gap_mse"] for r in all_seeds])),
                 mse_sd=float(np.std([r["clean_gap_mse"] for r in all_seeds],ddof=1)),
                 linear_mse=all_seeds[0]["linear_gap_mse"])
        for stage in ("initial","trained"):
            out[stage+"_frequency_mae_mean"]=float(np.mean([r[stage]["frequency_mae"] for r in all_seeds]))
            out[stage+"_frequency_mae_sd"]=float(np.std([r[stage]["frequency_mae"] for r in all_seeds],ddof=1))
            out[stage+"_all_three_pass_count"]=sum(r[stage]["all_within_tolerance"] for r in all_seeds)
        output_summary[c]=out
    parent.write(output/"summary.json",dict(seeds=PLAN["training_seeds"],n_train=384,n_validation=96,n_test=192,
       tolerance=PLAN["tolerance_cycles"],sources=sources,center_artifacts=PLAN["center_sha256"],corpora=output_summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","evaluate"))
    p.add_argument("--corpus",choices=PLAN["corpora"])
    p.add_argument("--seed",type=int,choices=PLAN["training_seeds"])
    p.add_argument("--output",type=Path,default=HERE/"results")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.action=="fit":
        if a.seed is None or a.corpus is None: p.error("fit requires --seed and --corpus")
        fit_seed(a.corpus,a.seed,a.output)
    else:
        evaluate(a.output)
