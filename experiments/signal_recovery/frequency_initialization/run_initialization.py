"""Intervene on theta alone using frequency centers estimated on visible training signals."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/"validation_patience"))
import engine
import experiment as blind
from fit import Model, P, config, digest, estimate, extract, split

PLAN=json.loads((HERE/"protocol.json").read_text())
CENTER_PATH=HERE/PLAN["centers"]
NATIVE=Model


def write(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def sources():
    blind.verify_protocol()
    if digest(CENTER_PATH)!=PLAN["center_sha256"] or digest(BASE/"validation_patience"/"engine.py")!=PLAN["engine_sha256"]:
        raise ValueError("Center estimate or validation engine differs from frozen protocol")
    return dict(native=blind.hashes(),control_snapshot=blind.snapshot(),centers=digest(CENTER_PATH),
                protocol=digest(HERE/"protocol.json"), driver=digest(Path(__file__)))


def non_frequency_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name!="theta":
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def informed(cfg,seed):
    # All stages initialize the native object normally, then replace exactly one existing parameter.
    model=NATIVE(cfg)
    default_initial_sha=blind.initial_state_digest(model)
    non_theta=non_frequency_digest(model)
    untouched_rng=torch.random.get_rng_state()
    baseline_theta=model.theta.detach().clone()
    centers=np.asarray(json.loads(CENTER_PATH.read_text())["model"]["f"])
    if centers.shape!=(3,) or np.any(np.diff(centers)<=0):
        raise ValueError("Expected three ordered center estimates")
    rng=np.random.default_rng(seed+PLAN["jitter_seed_offset"])
    w=PLAN["jitter_half_width_cycles_per_time"]
    jitter=rng.uniform(-w,w,centers.size)
    with torch.no_grad():
        model.theta.copy_(torch.as_tensor(2*math.pi*(centers+jitter),dtype=model.theta.dtype))
    if (non_theta!=non_frequency_digest(model) or not torch.equal(untouched_rng,torch.random.get_rng_state())
            or torch.equal(baseline_theta,model.theta)):
        raise AssertionError("Unexpected change outside the frequency initialization")
    return model,dict(unmodified_initial_sha256=default_initial_sha, non_theta_sha256=non_theta,
        informed_initial_sha256=blind.initial_state_digest(model), centers=centers.tolist(), jitter=jitter.tolist(),
        theta_rad_per_time=model.theta.detach().double().tolist(), blind_theta_rad_per_time=baseline_theta.double().tolist())


def fit_one(seed,output):
    controls=sources()
    train=extract(split("train"))
    val=extract(split("validation"))
    captured=[]
    def factory(cfg):
        model,information=informed(cfg,seed)
        captured.append(information)
        return model
    with patch.object(engine,"Model",factory):
        model,trace=engine.fit_model(seed,train,val,config(),batch_size=P["batch_size"],learning_rate=P["adam_lr"])
    if len(captured)!=1:
        raise AssertionError("Expected one native model construction")
    blind.check_stopping(trace)
    if 1+int(np.argmin(trace["validation_trace"]))!=trace["selected_epoch"]:
        raise AssertionError("Wrong validation checkpoint")
    path=output/f"seed_{seed}.pt"
    torch.save(model.state_dict(),path)
    write(output/f"seed_{seed}_fit.json",dict(seed=seed,initialization=captured[0],trace=trace,
          sha256=digest(path),sources=controls))
    print(seed,trace["selected_epoch"],trace["stopped_epoch"],flush=True)


def spectral(theta,log_radius):
    fs=np.abs(np.asarray(theta))/(2*math.pi)
    order=np.argsort(fs,kind="stable")
    fs=fs[order]
    decay=-np.asarray(log_radius)[order]
    errs=np.abs(fs-P["frequencies"])
    return dict(f=fs.tolist(),decay=decay.tolist(),frequency_mae=float(np.mean(errs)),
        decay_mae=float(np.mean(np.abs(decay-P["decay_rates"]))),frequency_absolute_errors=errs.tolist(),
        all_three=bool(np.all(errs<=PLAN["absolute_frequency_tolerance_cycles_per_time"])))


def measure(model, batch, target):
    with torch.no_grad():
        pred=estimate(model.eval(),batch)[0]
    spec=spectral(model.theta.detach().double().numpy(),model.log_radius.detach().double().numpy())
    per_series=(pred.double()-target.double()).square().mean((1,2))
    spec.update(clean_mse=float(per_series.mean()))
    return spec,pred.numpy(),per_series.numpy()


def evaluate(output):
    hashes=sources()
    # Read every recorded fit and verify stopping/checkpoint hashes before accessing the held-out labels.
    fits={}; controls={}
    for seed in PLAN["seeds"]:
        fit_record=json.loads((output/f"seed_{seed}_fit.json").read_text())
        control_path=BASE/"validation_patience"/"results"/f"seed_{seed}_fit.json"
        ctl=json.loads(control_path.read_text())
        blind.check_stopping(ctl)
        blind.check_stopping(fit_record["trace"])
        if (fit_record["sources"]!=hashes or ctl["hashes"]!=blind.snapshot()
                or fit_record["initialization"]["unmodified_initial_sha256"]!=ctl["initial_state_sha256"]):
            raise ValueError(f"{seed}: unpaired initialization or source")
        if digest(output/f"seed_{seed}.pt")!=fit_record["sha256"] or digest(control_path.with_name(f"seed_{seed}.pt"))!=ctl["checkpoint_sha256"]:
            raise ValueError(f"{seed}: checkpoint mismatch")
        if any(1+np.argmin(x["validation_trace"])!=x["selected_epoch"] for x in (ctl,fit_record["trace"])):
            raise ValueError("incorrect checkpoint selection")
        fits[seed]=fit_record
        controls[seed]=ctl
    with patch.dict(P["split_seeds"],{"test":PLAN["new_test_seed"]}), patch.dict(P["split_sizes"],{"test":PLAN["new_test_series"]}):
        test=split("test")
    batch=extract(test)
    records=[]
    for seed in PLAN["seeds"]:
        torch.manual_seed(seed)
        informed_model,init=informed(config(),seed)
        if init!=fits[seed]["initialization"]:
            raise ValueError("initialization replay failed")
        torch.manual_seed(seed)
        control=NATIVE(config()).cpu()
        if non_frequency_digest(control)!=non_frequency_digest(informed_model):
            raise AssertionError("Non-frequency tensors differ")
        rec={"seed":seed}
        arrays={}
        for label,model,root,trace in (("blind",control,BASE/"validation_patience"/"results",controls[seed]),
                                      ("informed",informed_model,output,fits[seed]["trace"])):
            initial=spectral(model.theta.detach().double().numpy(),model.log_radius.detach().double().numpy())
            model.load_state_dict(torch.load(root/f"seed_{seed}.pt",weights_only=True,map_location="cpu"),strict=True)
            selected,pred,errors=measure(model,batch,test["clean"])
            compare,_,_,_,_=estimate(model.eval(),batch,context_query_values=torch.full_like(batch["y"],123.0),
                mask=torch.ones_like(batch["y"]))
            np.testing.assert_array_equal(pred,compare.detach().numpy())
            rec[label]=dict(initial=initial,selected=selected,selected_epoch=trace["selected_epoch"],
                            stopped_epoch=trace["stopped_epoch"],checkpoint_sha256=digest(root/f"seed_{seed}.pt"))
            arrays[label+"_pred"]=pred
            arrays[label+"_series_mse"]=errors
        out=output/f"seed_{seed}_holdout.npz"
        np.savez_compressed(out,**arrays)
        rec["arrays_sha256"]=digest(out)
        records.append(rec)
    totals={}
    for label in ("blind","informed"):
        totals[label]={}
        for stage in ("initial","selected"):
            ms=[r[label][stage] for r in records]
            keys=["frequency_mae","decay_mae"]+(["clean_mse"] if stage=="selected" else [])
            totals[label][stage]={k:{"mean":float(np.mean([m[k] for m in ms])),
                "sd":float(np.std([m[k] for m in ms],ddof=1))} for k in keys}
            totals[label][stage]["all_three_within_tolerance_count"]=sum(m["all_three"] for m in ms)
    paired={}
    for key in ("frequency_mae","clean_mse"):
        dv=np.array([r["informed"]["selected"][key]-r["blind"]["selected"][key] for r in records])
        se=dv.std(ddof=1)/math.sqrt(len(records))
        paired[key]=dict(values=dv.tolist(),mean=float(dv.mean()),sd=float(dv.std(ddof=1)),
            ci95_seed_t=[float(dv.mean()-2.7764451051977987*se),float(dv.mean()+2.7764451051977987*se)],
            number_improved=int(np.sum(dv<0)))
    classical_data=json.loads((BASE/"classical_reference/results/summary.json").read_text())
    classical=dict(frequency_mae=classical_data["shared_parameters"]["two_sided"]["frequency_mae"],
        clean_mse=classical_data["cohorts"][str(PLAN["new_test_seed"])]["methods"]["two_sided"]["classical_mse"],
        parameter_provenance=classical_data["shared_parameters"]["two_sided"]["fit_file_sha256"])
    if classical["parameter_provenance"]!=PLAN["center_sha256"]:
        raise ValueError("Unmatched classical reference")
    write(output/"summary.json",dict(seeds=PLAN["seeds"],test_seed=PLAN["new_test_seed"],n_test=len(test["x"]),
        sources=hashes,records=records,summary=totals,paired_delta_informed_minus_blind=paired,classical_reference=classical))
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","evaluate"))
    parser.add_argument("--seed",type=int,choices=PLAN["seeds"])
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action=="fit":
        if args.seed is None:
            parser.error("--seed required to fit")
        fit_one(args.seed,args.output)
    else:
        evaluate(args.output)
