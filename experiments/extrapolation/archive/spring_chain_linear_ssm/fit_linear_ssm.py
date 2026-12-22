"""Identify a continuous-time linear Gaussian model from supervised training forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eig, expm, logm
from data import load_split

HERE = Path(__file__).resolve().parent
WINDOW = 4
RANKS = (2, 4, 6, 8, 10, 12, 16)
RELATIVE_SINGULAR_CUTOFF = 1e-5


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    return {path.name: digest(path) for path in (Path(__file__), HERE / "data.py")}


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def split(name):
    return {key: value.double().numpy() for key,value in load_split(name).items()}


def real_part(array):
    if np.max(np.abs(array.imag)) > 1e-7*max(1.,np.max(np.abs(array.real))):
        raise ValueError("A real-valued continuous-time representation is unavailable for this order")
    return array.real


def observation_design(times, p):
    """C exp(G (t - t_ref)) maps the state at t_ref to each observation time."""
    times = np.asarray(times)
    eigenvalues, vectors = eig(p["generator"])
    if np.linalg.cond(vectors)>1e8:
        # Handles a non-diagonalizable fitted generator without changing its dynamics.
        return np.stack([p["C"] @ expm(p["generator"]*float(t-p["t_ref"]))
                         for t in times.ravel()]).reshape(*times.shape, *p["C"].shape)
    scale = np.exp((times[...,None] - p["t_ref"])*eigenvalues)
    matrix = ((p["C"] @ vectors) * scale[...,None,:]) @ np.linalg.inv(vectors)
    return real_part(matrix)


def predict(p, x, x_mask, x_mark, y_mark):
    A = observation_design(x_mark[...,0], p)
    weights = x_mask / p["obs_variance"]
    prior_precision = np.linalg.inv(p["prior_cov"])
    precision = prior_precision + np.einsum("ntci,ntc,ntcj->nij",A,weights,A,optimize=True)
    rhs = prior_precision @ p["prior_mean"] + np.einsum("ntci,ntc->ni", A,weights*x,optimize=True)
    posterior_mean = np.linalg.solve(precision, rhs[...,None])[...,0]
    B = observation_design(y_mark[...,0], p)
    return np.einsum("ntci,ni->ntc",B,posterior_mean,optimize=True)


def context_arguments(dataset):
    return {key: dataset[key] for key in ("x","x_mask","x_mark","y_mark")}


def fit_candidate(windows, basis, train, dt, rank):
    z = windows @ basis[:,:rank]
    x0 = z[:,:-1].reshape(-1,rank)
    x1 = z[:,1:].reshape(-1,rank)
    transition = np.linalg.lstsq(x0,x1,rcond=None)[0].T
    generator = real_part(logm(transition)) / dt
    if not np.allclose(expm(generator*dt),transition,atol=1e-7,rtol=1e-7):
        raise ValueError("Could not verify the continuous transition at one training step")
    c = np.linalg.lstsq(z.reshape(-1,rank),train["y"][:,:z.shape[1]].reshape(-1,train["y"].shape[-1]),rcond=None)[0].T
    z_ref=z[:,0]
    p=dict(generator=generator,C=c,t_ref=train["y_mark"][0,0,0],prior_mean=z_ref.mean(axis=0),
           prior_cov=np.cov(z_ref,rowvar=False))
    A=observation_design(train["x_mark"][...,0],p)
    estimate=np.einsum("ntci,ni->ntc",A,z_ref,optimize=True)
    weights=train["x_mask"]
    p["obs_variance"]=np.maximum(((estimate-train["x"])**2*weights).sum((0,1))/weights.sum((0,1)),1e-10)
    if not np.all(np.isfinite(p["obs_variance"])):
        raise ValueError("Nonfinite observation residual variance")
    return p


def fit(directory):
    train,validation=split("train"),split("validation")
    y=train["y"]
    times=train["y_mark"][...,0]
    dt=float(np.diff(times[0]).mean())
    if not np.allclose(np.diff(times,axis=1),dt) or not np.allclose(times,times[:1]):
        raise ValueError("Identification requires equally spaced training target trajectories")
    windows=np.lib.stride_tricks.sliding_window_view(y,WINDOW,axis=1).swapaxes(-2,-1)
    windows=windows.reshape(windows.shape[0],windows.shape[1],-1)
    _,sv,vt=np.linalg.svd(windows.reshape(-1,windows.shape[-1]),full_matrices=False)
    effective_rank=int((sv/sv[0]>RELATIVE_SINGULAR_CUTOFF).sum())
    best=np.inf
    scores={}
    for rank in RANKS:
        if rank>effective_rank:
            scores[str(rank)]={"status":"below_singular_value_threshold"}
            continue
        try:
            parameters=fit_candidate(windows,vt.T,train,dt,rank)
            pred=predict(parameters,**context_arguments(validation))
            mse=float(np.mean((pred-validation["y"])**2))
            if not np.isfinite(mse): raise ValueError("nonfinite validation")
        except (ValueError,np.linalg.LinAlgError) as error:
            scores[str(rank)]={"status":str(error)}
            continue
        scores[str(rank)]={"status":"fit", "validation_clean_mse":mse}
        if mse<best:
            best,selected_rank,selected=mse,rank,parameters
    if not np.isfinite(best):
        raise RuntimeError(f"No valid state order: {scores}")
    path=directory/"parameters.npz"
    np.savez_compressed(path,**selected)
    record=dict(method="Learned linear SSM", selection="validation_clean_mse",selected_rank=selected_rank,
                singular_values=sv.tolist(),relative_singular_threshold=RELATIVE_SINGULAR_CUTOFF,
                candidate_ranks=scores,delay_window=WINDOW,validation_mse=best,sources=sources(),
                checkpoint_sha256=digest(path),sensor_noise_sd=np.sqrt(selected["obs_variance"]).tolist())
    write_json(directory/"selection.json",record)
    print(json.dumps(record,indent=2))


def evaluate(directory):
    selected=json.loads((directory/"selection.json").read_text())
    path=directory/"parameters.npz"
    if selected["sources"]!=sources() or digest(path)!=selected["checkpoint_sha256"]:
        raise ValueError("Unverified model or source")
    with np.load(path) as a:
        parameters=dict(a)
    validation=split("validation")
    pred=predict(parameters,**context_arguments(validation))
    np.testing.assert_allclose(np.mean((pred-validation["y"])**2),selected["validation_mse"],rtol=1e-10)
    test=split("test")
    inputs=context_arguments(test)
    pred=predict(parameters,**inputs)
    sparse={**{k:v[:2] for k,v in inputs.items()},"y_mark":inputs["y_mark"][:2,::9]}
    np.testing.assert_allclose(predict(parameters,**sparse),pred[:2,::9],atol=1e-10,rtol=1e-10)
    profile=((pred-test["y"])**2).mean((0,2))
    archive=directory/"predictions.npz"
    np.savez_compressed(archive,prediction=pred)
    record=dict(method=selected["method"],lead_times=test["y_mark"][0,:,0].tolist(),
                lead_mse=profile.tolist(),band_mse=[float(v.mean()) for v in (profile[:32],profile[32:64],profile[64:])],
                validation_mse=selected["validation_mse"],selected_rank=selected["selected_rank"],
                checkpoint_sha256=digest(path),predictions_sha256=digest(archive),test_trajectories=len(pred))
    write_json(directory/"fit.json",record)
    print(record["method"],record["band_mse"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("fit","evaluate"))
    parser.add_argument("--output",type=Path,default=HERE/"results/linear_ssm")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action=="fit":
        fit(args.output)
    else:
        evaluate(args.output)
